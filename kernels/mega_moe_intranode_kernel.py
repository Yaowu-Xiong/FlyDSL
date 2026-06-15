# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors

"""FlyDSL intra-node ``mega_moe`` mega-kernel (dispatch phase).

This is the device side of the FlyDSL port of DeepGEMM's
``sm100_fp8_fp4_mega_moe`` (see
``DeepGEMM/deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_mega_moe.cuh``
and ``.../layout/mega_moe.cuh`` / ``.../scheduler/mega_moe.cuh``). It is a
single fused, warp-specialised kernel; this milestone implements ONLY the
dispatch role and stubs the compute roles (load / mma / epilogue /
combine), mirroring the DeepGEMM warp-role split.

Parity notes (AMD gfx950 vs NVIDIA SM100):

* Wavefronts are 64 lanes (not 32). All lane-strided loops use step 64.
* NVIDIA-specific machinery is replaced by portable equivalents:
  - TMA load/store pulls  -> ``buffer_load`` / ``buffer_store`` (P2P).
  - ``__reduce_*_sync`` round-robin rank peeling over ``kNumRanks`` lanes
    -> a scalar loop over the (compile-time, <= 8) ranks, computed
    redundantly on every lane (no warp shuffle needed).
  - NVLink barriers + packed ``expert_send_count`` arrival counting ->
    a grid barrier (atomic counter + ``mori`` wait) plus the packed
    ``expert_recv_count_sum`` high-bits "all ranks arrived" spin, exactly
    like DeepGEMM's ``fetch_expert_recv_count``.
  - Per-block LDS counting of ``expert_token_count`` is dropped; each
    token-topk does one global atomic slot-allocation on
    ``expert_send_count`` directly (simpler, correct; the LDS aggregation
    was a throughput optimisation and is deferred).

The byte layout is identical to the host op (``mega_moe_intranode_op.py``)
so the same ``Workspace`` / ``Buffer`` offset math applies. Every remote
segment address is ``peer_base[pe] + offset``.

Launcher contract (called by ``FlyDSLMegaMoEIntraNodeOp``)::

    fn(addr_local_base, addr_peer_base, addr_cumulative_stats,
       num_tokens, stream)

* ``addr_local_base``    : i64, this rank's symmetric-buffer head.
* ``addr_peer_base``     : i64, device array ``i64[world_size]`` of peer
                           buffer heads (``addr_peer_base[rank] ==
                           addr_local_base``).
* ``addr_cumulative_stats``: i64, ``int32[num_experts_per_rank]`` or 0.
* ``num_tokens``         : i32, this rank's current token count.
"""

from __future__ import annotations

import mori.ir.flydsl as mori_shmem

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm as _llvm_d
from flydsl.expr import T, arith, const_expr, range_constexpr
from flydsl.expr.buffer_ops import (
    buffer_load,
    buffer_store,
    create_buffer_resource_from_addr,
)
from flydsl.expr.typing import Stream

from .mega_moe_intranode_op import (
    _align,
    _num_max_pool_tokens,
    _num_padded_sf_pool_tokens,
    _KCANDIDATE_BLOCK_M,
)

# Bump when generated kernel shape changes.
_MEGA_MOE_JIT_SCHEMA_VERSION = "v1-dispatch-2026-06"


# --------------------------------------------------------------------------
# Low-level device helpers (mirrors dispatch_combine_intranode_kernel.py).
# --------------------------------------------------------------------------
def _to_i64(v):
    """Zero-extend an i32 value to i64 ``ArithValue``."""
    return arith.extui(T.i64(), arith.unwrap(v))


def _to_i32(v):
    """Truncate an i64 value to i32 ``ArithValue``."""
    return arith.trunci(T.i32(), arith.unwrap(v))


def _c64(x):
    """i64 constant from a Python int."""
    return arith.constant(x, type=T.i64())


def _to_ptr_global(v):
    """Cast an i64 address to ``!llvm.ptr<1>`` (global address space)."""
    return _llvm_d.IntToPtrOp(_llvm_d.PointerType.get(address_space=1), arith.unwrap(v)).result


def store_i32_system(addr_i64, val):
    """System-scope release i32 store at ``addr_i64``."""
    gptr = _to_ptr_global(addr_i64)
    _llvm_d.StoreOp(arith.unwrap(val), gptr, alignment=4,
                    ordering=_llvm_d.AtomicOrdering.release, syncscope="one-as")


def fence_system_acquire():
    """System-scope acquire fence."""
    _llvm_d.FenceOp(_llvm_d.AtomicOrdering.acquire, syncscope="one-as")


def fence_system_release():
    """System-scope release fence."""
    _llvm_d.FenceOp(_llvm_d.AtomicOrdering.release, syncscope="one-as")


def atomic_add_i32(addr_i64, val):
    """Monotonic global 32-bit ``atomic fetch-and-add``; returns old value."""
    ptr = _to_ptr_global(addr_i64)
    return _llvm_d.AtomicRMWOp(
        _llvm_d.AtomicBinOp.add, ptr, arith.unwrap(val),
        _llvm_d.AtomicOrdering.monotonic).res


def atomic_add_u64_release_sys(addr_i64, val_i64):
    """System-scope release 64-bit ``atomic add`` (cross-rank signal)."""
    ptr = _to_ptr_global(addr_i64)
    return _llvm_d.AtomicRMWOp(
        _llvm_d.AtomicBinOp.add, ptr, arith.unwrap(val_i64),
        _llvm_d.AtomicOrdering.release, syncscope="one-as").res


# --------------------------------------------------------------------------
# Kernel builder.
# --------------------------------------------------------------------------
def make_mega_moe_kernel(
    *,
    rank: int,
    world_size: int,
    num_experts: int,
    num_topk: int,
    hidden: int,
    intermediate_hidden: int,
    num_max_tokens_per_rank: int,
    layout,
    block_m: int,
    num_sms: int,
    num_warps_per_block: int,
    num_dispatch_warps: int,
):
    """Build the warp-specialised mega_moe ``@flyc.kernel``.

    ``layout`` is the host ``_MegaMoELayout`` (byte offsets). Geometry is
    fully baked in; the kernel only takes runtime base pointers + token
    count.
    """
    npes = world_size
    epr = num_experts // world_size
    m = num_max_tokens_per_rank
    nmre = npes * m  # num_max_recv_tokens_per_expert (== src_token_topk slab)
    block_threads = num_warps_per_block * 64
    global_warp_num = num_sms * num_warps_per_block

    # Pool sizing (replicates host helpers so the kernel and the host views
    # agree on strides). ``padded_sf`` is the *max* over candidate BLOCK_M,
    # matching the host's M-major SF view stride.
    num_max_pool_tokens = _num_max_pool_tokens(npes, m, num_topk, epr)
    padded_sf = max(_num_padded_sf_pool_tokens(num_max_pool_tokens, bm) for bm in _KCANDIDATE_BLOCK_M)
    sf_block_m = _align(block_m, 128)

    # Dispatch lane mapping (DeepGEMM ``kNumTokensPerWarp`` adapted to 64).
    tokens_per_warp = max(1, 64 // num_topk)
    activate_lanes = tokens_per_warp * num_topk

    # Token / SF chunking.
    n_i32 = hidden // 4               # fp8 token bytes / 4
    sf_uint32 = hidden // 128         # K-major SF words per token

    # Byte offsets (compile-time).
    off_barrier = layout.barrier_off
    off_send = layout.expert_send_count_off
    off_recv = layout.expert_recv_count_off
    off_sum = layout.expert_recv_count_sum_off
    off_l1arr = layout.l1_arrival_count_off
    off_srctt = layout.src_token_topk_idx_off
    off_tsm = layout.token_src_metadata_off
    off_inp_tok = layout.input_token_off
    off_inp_sf = layout.input_sf_off
    off_inp_idx = layout.input_topk_idx_off
    off_inp_wts = layout.input_topk_weights_off
    off_l1_tok = layout.l1_token_off
    off_l1_sf = layout.l1_sf_off
    off_l1_wts = layout.l1_topk_weights_off

    # Cross-rank "all ranks arrived" threshold: sum high 32 bits == npes.
    sum_arrival_threshold = npes * (1 << 32) - 1
    _INF = 1 << 30  # signed-safe sentinel for min-reduction

    @flyc.kernel(known_block_size=[block_threads, 1, 1])
    def mega_moe_intranode(
        addr_local_base: fx.Int64,
        addr_peer_base: fx.Int64,
        addr_cumulative_stats: fx.Int64,
        num_tokens: fx.Int32,
    ):
        tid = fx.thread_idx.x
        bid = fx.block_idx.x
        lane = tid & 63
        warp = tid >> 6
        global_warp_id = bid * num_warps_per_block + warp

        _FALSE = arith.constant(0) == arith.constant(1)
        _TRUE = arith.constant(0) == arith.constant(0)

        def _and(a, b):
            return arith.select(a, b, _FALSE)

        def _or(a, b):
            return arith.select(a, _TRUE, b)

        def _not(a):
            return arith.select(a, _FALSE, _TRUE)

        def _min(a, b):
            return arith.select(a < b, a, b)

        _r_peer = create_buffer_resource_from_addr(addr_peer_base)

        def _peer_base(pe):
            return buffer_load(_r_peer, pe, vec_width=1, dtype=T.i64())

        # =================================================================
        # Warp role: DISPATCH
        # -----------------------------------------------------------------
        # NOTE: this milestone runs dispatch on every warp
        # (``num_dispatch_warps == num_warps_per_block``). The role gate is
        # kept so the compute roles can slot in later without reshaping the
        # kernel; with the default config the predicate is always true.
        # =================================================================
        if warp < num_dispatch_warps:
            # -------------------------------------------------------------
            # Phase A+B: slot-allocate per (token, topk) and push the
            # source token-topk index to the destination rank.
            #
            # DeepGEMM counts into LDS first, then does one packed atomic
            # per expert; here each valid token-topk does a single global
            # atomic on ``expert_send_count[expert]`` (low 32 bits). The
            # returned old value is this token's slot within
            # ``(dst_local_expert, src_rank)``; the running total ends up
            # in ``expert_send_count`` for Phase C.
            # -------------------------------------------------------------
            _r_idx = create_buffer_resource_from_addr(addr_local_base + _c64(off_inp_idx))
            for i in range(global_warp_id * tokens_per_warp, num_tokens, global_warp_num * tokens_per_warp):
                tok = i + lane // num_topk
                if lane < activate_lanes:
                    if tok < num_tokens:
                        ttk = i * num_topk + lane          # flat (token*topk + topk_slot)
                        expert = _to_i32(buffer_load(_r_idx, ttk, vec_width=1, dtype=T.i64()))
                        if expert >= 0:
                            dst_pe = expert // epr
                            local_e = expert % epr
                            send_addr = addr_local_base + _c64(off_send) + _to_i64(expert) * 8
                            slot = atomic_add_i32(send_addr, arith.constant(1))
                            # src_token_topk_idx[local_e][rank][slot] on dst.
                            idx = local_e * (npes * nmre) + rank * nmre + slot
                            dst_addr = (_peer_base(dst_pe) + _c64(off_srctt)
                                        + _to_i64(idx) * 4)
                            store_i32_system(dst_addr, ttk)

            # -------------------------------------------------------------
            # Grid barrier #1: all blocks have finished pushing.
            # -------------------------------------------------------------
            fx.barrier()
            if tid == 0:
                atomic_add_i32(addr_local_base + _c64(off_barrier), arith.constant(1))
            mori_shmem.int32_wait_until_equals(addr_local_base + _c64(off_barrier), num_sms)
            fence_system_acquire()
            fx.barrier()

            # -------------------------------------------------------------
            # Phase C (block 0 only): publish per-rank receive counts and
            # accumulate the packed ``expert_recv_count_sum`` on every
            # destination rank. The packed high bits (1 << 32 per rank)
            # let the pull phase detect "all ranks arrived".
            # -------------------------------------------------------------
            if bid == 0:
                _r_send_i32 = create_buffer_resource_from_addr(addr_local_base + _c64(off_send))
                for e in range(tid, num_experts, block_threads):
                    c_low = buffer_load(_r_send_i32, e * 2, vec_width=1, dtype=T.i32())
                    dst_pe = e // epr
                    local_e = e % epr
                    # recv_count[rank][local_e] (low word) on dst.
                    rc_addr = (_peer_base(dst_pe) + _c64(off_recv)
                               + _to_i64(rank * epr + local_e) * 8)
                    store_i32_system(rc_addr, c_low)
                    # recv_count_sum[local_e] += (1 << 32) | c_low on dst.
                    sum_addr = _peer_base(dst_pe) + _c64(off_sum) + _to_i64(local_e) * 8
                    packed = _c64(1 << 32) + _to_i64(c_low)
                    atomic_add_u64_release_sys(sum_addr, packed)

            # -------------------------------------------------------------
            # Phase D: wait until every rank has published its counts
            # (cross-rank sync). Mirrors ``fetch_expert_recv_count``.
            # -------------------------------------------------------------
            for e in range(lane, epr, 64):
                mori_shmem.uint64_wait_until_greater_than(
                    addr_local_base + _c64(off_sum) + _to_i64(e) * 8, sum_arrival_threshold)
            fence_system_acquire()
            fx.barrier()

            # -------------------------------------------------------------
            # Phase E: pull tokens / SF / weights from source ranks into
            # the shared L1 pool, write source metadata, bump the per-block
            # arrival count.
            #
            # The flattened receive-token index ``flat_idx`` enumerates the
            # per-expert concatenation (no BLOCK_M padding). For each one we
            # recover (expert, token-in-expert, pool block offset) by
            # scanning experts, then (source rank, token-in-rank) by the
            # round-robin min-peeling DeepGEMM uses.
            # -------------------------------------------------------------
            _r_sum_i32 = create_buffer_resource_from_addr(addr_local_base + _c64(off_sum))
            _r_recv_i32 = create_buffer_resource_from_addr(addr_local_base + _c64(off_recv))
            _r_srctt = create_buffer_resource_from_addr(addr_local_base + _c64(off_srctt))
            _r_l1wts = create_buffer_resource_from_addr(addr_local_base + _c64(off_l1_wts))
            _r_tsm = create_buffer_resource_from_addr(addr_local_base + _c64(off_tsm))

            def _count_sum(e):
                return buffer_load(_r_sum_i32, e * 2, vec_width=1, dtype=T.i32())

            def _rank_count(r, e):
                return buffer_load(_r_recv_i32, (r * epr + e) * 2, vec_width=1, dtype=T.i32())

            for flat_idx in range(global_warp_id, num_max_pool_tokens, global_warp_num):
                # --- Scan experts: find expert + token-in-expert + pool
                #     block offset for this flat receive index. ---
                start = arith.constant(0)
                blocks = arith.constant(0)
                chosen_e = arith.constant(0)
                tie = arith.constant(0)               # token_idx_in_expert
                pool_block_off = arith.constant(0)
                efound = _FALSE
                for e in range_constexpr(epr):
                    cnt = _count_sum(e)
                    here = _and(_not(efound), _and(flat_idx >= start, flat_idx < start + cnt))
                    chosen_e = arith.select(here, arith.constant(e), chosen_e)
                    tie = arith.select(here, flat_idx - start, tie)
                    pool_block_off = arith.select(here, blocks, pool_block_off)
                    efound = _or(efound, here)
                    start = start + cnt
                    blocks = blocks + (cnt + (block_m - 1)) // block_m
                valid = efound

                if valid:
                    # --- Round-robin min-peeling over ranks (scalar; runs
                    #     identically on every lane). ---
                    rem = [_rank_count(r, chosen_e) for r in range_constexpr(npes)]
                    offset = arith.constant(0)
                    slot = tie
                    chosen_rank = arith.constant(0)
                    tir = arith.constant(0)            # token_idx_in_rank
                    found = _FALSE
                    for _round in range_constexpr(npes):
                        fp = found
                        num_active = arith.constant(0)
                        minv = arith.constant(_INF)
                        for r in range_constexpr(npes):
                            act = rem[r] > 0
                            num_active = num_active + arith.select(act, arith.constant(1), arith.constant(0))
                            minv = arith.select(_and(act, rem[r] < minv), rem[r], minv)
                        div_safe = arith.select(num_active > 0, num_active, arith.constant(1))
                        num_round = minv * num_active
                        hit = _and(_and(_not(fp), num_active > 0), slot < num_round)
                        slot_in_round = slot % div_safe
                        seen = arith.constant(0)
                        for r in range_constexpr(npes):
                            act = rem[r] > 0
                            is_this = _and(_and(hit, act), seen == slot_in_round)
                            chosen_rank = arith.select(is_this, arith.constant(r), chosen_rank)
                            seen = seen + arith.select(act, arith.constant(1), arith.constant(0))
                        tir = arith.select(hit, offset + slot // div_safe, tir)
                        found = _or(fp, hit)
                        adv = _and(_not(fp), _not(hit))
                        slot = arith.select(adv, slot - num_round, slot)
                        offset = arith.select(adv, offset + minv, offset)
                        for r in range_constexpr(npes):
                            rem[r] = arith.select(adv, rem[r] - _min(rem[r], minv), rem[r])

                    # --- Decode the source token-topk index (written by the
                    #     source rank's Phase B into our workspace). ---
                    src_slot = (chosen_e * (npes * nmre) + chosen_rank * nmre + tir)
                    ttk_src = buffer_load(_r_srctt, src_slot, vec_width=1, dtype=T.i32())
                    src_token = ttk_src // num_topk
                    src_topk = ttk_src % num_topk

                    pool_token_idx = pool_block_off * block_m + tie

                    # --- Pull the token embedding (fp8) from the source
                    #     rank's input buffer into the L1 pool. ---
                    src_tok_addr = (_peer_base(chosen_rank) + _c64(off_inp_tok)
                                    + _to_i64(src_token) * hidden)
                    dst_tok_addr = (addr_local_base + _c64(off_l1_tok)
                                    + _to_i64(pool_token_idx) * hidden)
                    _r_src_tok = create_buffer_resource_from_addr(src_tok_addr)
                    _r_dst_tok = create_buffer_resource_from_addr(dst_tok_addr)
                    for off in range(lane * 4, n_i32, 256):
                        vec = buffer_load(_r_src_tok, off, vec_width=4, dtype=T.i32())
                        buffer_store(vec, _r_dst_tok, off)

                    # --- Pull SF, K-major source -> M-major pool (UTCCP
                    #     4x32 transpose within each 128-elem group). ---
                    idx128 = tie % block_m
                    sf_within = ((tie // block_m) * sf_block_m
                                 + (idx128 & 0xFFFFFF80)
                                 + (idx128 & 31) * 4
                                 + ((idx128 >> 5) & 3))
                    sf_pool_idx = pool_block_off * sf_block_m + sf_within
                    src_sf_addr = (_peer_base(chosen_rank) + _c64(off_inp_sf)
                                   + _to_i64(src_token) * (hidden // 32))
                    _r_src_sf = create_buffer_resource_from_addr(src_sf_addr)
                    _r_dst_sf = create_buffer_resource_from_addr(addr_local_base + _c64(off_l1_sf))
                    for j in range(lane, sf_uint32, 64):
                        sf_word = buffer_load(_r_src_sf, j, vec_width=1, dtype=T.i32())
                        buffer_store(sf_word, _r_dst_sf, j * padded_sf + sf_pool_idx)

                    # --- Weights + source metadata + arrival count
                    #     (single lane per token). ---
                    if lane == 0:
                        wt_addr = (_peer_base(chosen_rank) + _c64(off_inp_wts)
                                   + _to_i64(ttk_src) * 4)
                        _r_src_wt = create_buffer_resource_from_addr(wt_addr)
                        wt = buffer_load(_r_src_wt, 0, vec_width=1, dtype=T.f32())
                        buffer_store(wt, _r_l1wts, pool_token_idx)

                        buffer_store(chosen_rank, _r_tsm, pool_token_idx * 3 + 0)
                        buffer_store(src_token, _r_tsm, pool_token_idx * 3 + 1)
                        buffer_store(src_topk, _r_tsm, pool_token_idx * 3 + 2)

                        fence_system_release()
                        l1arr_addr = (addr_local_base + _c64(off_l1arr)
                                      + _to_i64(pool_block_off + tie // block_m) * 4)
                        atomic_add_i32(l1arr_addr, arith.constant(1))

        # =================================================================
        # Warp roles: LOAD / MMA / EPILOGUE / COMBINE  (STUBBED)
        # -----------------------------------------------------------------
        # The compute phases (L1 GEMM + SwiGLU + L2 GEMM + combine
        # reduction) and the in-kernel workspace reset are not implemented
        # yet. When they land they gate here on ``warp`` ranges and consume
        # the L1 pool filled above; for now ``y`` is left untouched and the
        # host zeroes the workspace counters between calls.
        # =================================================================
        if const_expr(False):
            _ = (addr_cumulative_stats,)

    return mega_moe_intranode


def make_mega_moe_jit(
    *,
    rank: int,
    world_size: int,
    num_experts: int,
    num_topk: int,
    hidden: int,
    intermediate_hidden: int,
    num_max_tokens_per_rank: int,
    layout,
    block_m: int = 128,
    num_sms: int = 16,
    num_warps_per_block: int = 4,
    num_dispatch_warps: int = None,
):
    """Build the mega_moe JIT launcher.

    ``block_m`` must match the (future) compute kernel's per-expert
    BLOCK_M; it drives the L1 pool token packing and the SF M-major
    transpose. ``num_sms`` is the persistent grid size used by the grid
    barrier and MUST be <= the number of co-resident blocks (otherwise the
    barrier deadlocks).
    """
    if num_dispatch_warps is None:
        num_dispatch_warps = num_warps_per_block

    kernel = make_mega_moe_kernel(
        rank=rank,
        world_size=world_size,
        num_experts=num_experts,
        num_topk=num_topk,
        hidden=hidden,
        intermediate_hidden=intermediate_hidden,
        num_max_tokens_per_rank=num_max_tokens_per_rank,
        layout=layout,
        block_m=block_m,
        num_sms=num_sms,
        num_warps_per_block=num_warps_per_block,
        num_dispatch_warps=num_dispatch_warps,
    )

    block_threads = num_warps_per_block * 64

    # Closure vars that key the JIT cache: every input that affects the
    # emitted IR must appear here so a config change cannot reuse a stale
    # hsaco.
    _key = (
        rank, world_size, num_experts, num_topk, hidden, intermediate_hidden,
        num_max_tokens_per_rank, block_m, num_sms, num_warps_per_block,
        num_dispatch_warps, layout.total_bytes, _MEGA_MOE_JIT_SCHEMA_VERSION,
    )

    @flyc.jit
    def mega_moe_launch(
        addr_local_base: fx.Int64,
        addr_peer_base: fx.Int64,
        addr_cumulative_stats: fx.Int64,
        num_tokens: fx.Int32,
        stream: Stream = Stream(None),
    ):
        _ = _key
        kernel(
            addr_local_base,
            addr_peer_base,
            addr_cumulative_stats,
            num_tokens,
        ).launch(
            grid=(num_sms, 1, 1),
            block=(block_threads, 1, 1),
            stream=stream,
        )

    return mega_moe_launch
