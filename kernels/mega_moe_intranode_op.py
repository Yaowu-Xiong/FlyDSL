# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors

"""Python host wrapper for the FlyDSL intra-node ``mega_moe`` op.

This is the host-side surface of the FlyDSL port of DeepGEMM's
``fp8_fp4_mega_moe`` (NVIDIA SM100) onto AMD MI350 (gfx950/CDNA4). It
mirrors DeepGEMM's symmetric-buffer byte layout exactly (see
``DeepGEMM/csrc/apis/mega.hpp`` and
``DeepGEMM/deep_gemm/include/deep_gemm/layout/mega_moe.cuh``) so the
kernel can reuse the same ``Workspace`` / ``Buffer`` offset math, but the
symmetric allocation and P2P peer addressing go through mori shmem
instead of ``torch.distributed._symmetric_memory``.

The whole symmetric region is a single mori int8 allocation; every
sub-segment (workspace counters, input pools, L1/L2 activation pools,
combine staging) is a byte offset into it. A peer therefore only needs
one base-pointer table (``shmem_ptr_p2p`` of the buffer head per PE), and
any remote segment address is ``peer_base[pe] + offset``.

Milestone scope: this round implements the host only -- buffer layout,
views, peer pointers, validation, and a temporary dispatch-output debug
interface. ``transform_weights_for_mega_moe`` is stubbed and the kernel
launch lazily imports the (not-yet-written) dispatch kernel builder.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import mori.shmem as ms
import torch
from mori.shmem import mori_shmem_create_tensor

import flydsl.compiler as flyc
import flydsl.expr as fx

# Candidate per-expert BLOCK_M values; mirror
# ``layout::kCandidateBlockM`` in mega_moe.cuh. The pool token count is
# aligned to their LCM so any BLOCK_M divides it evenly.
_KCANDIDATE_BLOCK_M = (8, 16, 32, 64, 96, 128, 192)
_KMAX_CANDIDATE_BLOCK_M = 192
_KMIN_CANDIDATE_BLOCK_M = 8
_KLCM_CANDIDATE_BLOCK_M = 384  # token alignment (get_token_alignment_for_mega_moe)

# ``Workspace::kNumBarrierSignalBytes`` -- grid sync + NVLink barrier head.
_NUM_BARRIER_SIGNAL_BYTES = 32
# ``TokenSrcMetadata`` = 3 x uint32 (rank_idx, token_idx, topk_idx).
_TOKEN_SRC_METADATA_BYTES = 12

_MAX_INTRANODE_NPES = 8

# Wire dtype for dispatched tokens (OCP FP8 E4M3; gfx950 native).
_FP8_DTYPE = torch.float8_e4m3fn

_SUPPORTED_ACTIVATIONS = ("swiglu",)


def _ceil_div(x: int, y: int) -> int:
    return (x + y - 1) // y


def _align(x: int, y: int) -> int:
    return _ceil_div(x, y) * y


def get_token_alignment_for_mega_moe() -> int:
    """Parity with ``_C.get_token_alignment_for_mega_moe()``."""
    return _KLCM_CANDIDATE_BLOCK_M


def _num_max_pool_tokens(num_ranks: int, num_max_tokens_per_rank: int, num_topk: int,
                         num_experts_per_rank: int) -> int:
    """Mirror ``layout::get_num_max_pool_tokens``: worst-case received
    tokens plus per-expert BLOCK_M padding, aligned to the candidate LCM."""
    num_max_recv_tokens = num_ranks * num_max_tokens_per_rank
    num_max_experts_per_token = min(num_topk, num_experts_per_rank)
    return _align(
        num_max_recv_tokens * num_max_experts_per_token
        + num_experts_per_rank * (_KMAX_CANDIDATE_BLOCK_M - 1),
        _KLCM_CANDIDATE_BLOCK_M,
    )


def _num_padded_sf_pool_tokens(num_max_pool_tokens: int, block_m: int) -> int:
    """Mirror ``layout::get_num_padded_sf_pool_tokens``."""
    return (num_max_pool_tokens // block_m) * _align(block_m, 128)


@dataclass
class MegaMoEIntraNodeConfig:
    """Static configuration for the intra-node mega_moe op.

    ``num_max_tokens_per_rank`` is the raw request; the op aligns it to
    ``get_token_alignment_for_mega_moe()`` (384) before sizing buffers,
    matching ``get_symm_buffer_for_mega_moe``.
    """

    rank: int
    world_size: int
    num_experts: int
    num_topk: int
    hidden: int
    intermediate_hidden: int
    num_max_tokens_per_rank: int
    use_fp8_dispatch: bool = True
    activation: str = "swiglu"

    @property
    def num_experts_per_rank(self) -> int:
        return self.num_experts // self.world_size

    @property
    def aligned_num_max_tokens_per_rank(self) -> int:
        return _align(self.num_max_tokens_per_rank, _KLCM_CANDIDATE_BLOCK_M)

    @property
    def num_max_recv_tokens_per_expert(self) -> int:
        return self.world_size * self.aligned_num_max_tokens_per_rank

    @property
    def num_max_pool_tokens(self) -> int:
        return _num_max_pool_tokens(
            self.world_size, self.aligned_num_max_tokens_per_rank,
            self.num_topk, self.num_experts_per_rank,
        )

    @property
    def num_max_pool_blocks(self) -> int:
        return self.num_max_pool_tokens // _KMIN_CANDIDATE_BLOCK_M

    @property
    def num_max_padded_sf_pool_tokens(self) -> int:
        return max(
            _num_padded_sf_pool_tokens(self.num_max_pool_tokens, bm)
            for bm in _KCANDIDATE_BLOCK_M
        )


@dataclass(frozen=True)
class _MegaMoELayout:
    """Byte offsets and sizes of every symmetric-buffer segment.

    Built once per op from the (aligned) config. Workspace segments come
    first (mirroring ``Workspace::get_num_bytes`` accumulation order),
    followed by the input / L1 / L2 / combine data buffers (mirroring the
    ``Buffer`` chain in ``get_symm_buffer_size_for_mega_moe``).
    """

    # Workspace segment offsets.
    barrier_off: int
    expert_send_count_off: int
    expert_recv_count_off: int
    expert_recv_count_sum_off: int
    l1_arrival_count_off: int
    l2_arrival_mask_off: int
    src_token_topk_idx_off: int
    token_src_metadata_off: int
    workspace_bytes: int

    # Data buffer offsets.
    input_token_off: int
    input_sf_off: int
    input_topk_idx_off: int
    input_topk_weights_off: int
    l1_token_off: int
    l1_sf_off: int
    l1_topk_weights_off: int
    l2_token_off: int
    l2_sf_off: int
    combine_token_off: int

    total_bytes: int

    @staticmethod
    def build(cfg: "MegaMoEIntraNodeConfig") -> "_MegaMoELayout":
        num_ranks = cfg.world_size
        num_experts = cfg.num_experts
        epr = cfg.num_experts_per_rank
        m = cfg.aligned_num_max_tokens_per_rank
        hidden = cfg.hidden
        ih = cfg.intermediate_hidden
        num_topk = cfg.num_topk

        num_max_recv_per_expert = cfg.num_max_recv_tokens_per_expert
        pool_tokens = cfg.num_max_pool_tokens
        pool_blocks = cfg.num_max_pool_blocks
        padded_sf_pool = cfg.num_max_padded_sf_pool_tokens

        # --- Workspace (counters / signals), accumulation order matches
        #     Workspace::get_num_bytes ---
        off = 0
        barrier_off = off
        off += _NUM_BARRIER_SIGNAL_BYTES
        expert_send_count_off = off
        off += num_experts * 8
        expert_recv_count_off = off
        off += num_experts * 8
        expert_recv_count_sum_off = off
        off += epr * 8
        l1_arrival_count_off = off
        off += _align(pool_blocks, 2) * 4
        l2_arrival_mask_off = off
        off += pool_blocks * 8
        src_token_topk_idx_off = off
        off += epr * num_ranks * num_max_recv_per_expert * 4
        token_src_metadata_off = off
        off += pool_tokens * _TOKEN_SRC_METADATA_BYTES
        workspace_bytes = _align(off, 16)

        # --- Data buffers (Buffer chain) ---
        off = workspace_bytes
        input_token_off = off
        off += m * hidden                      # fp8 tokens
        input_sf_off = off
        off += m * (hidden // 32)              # SF bytes (= hidden/128 int32)
        input_topk_idx_off = off
        off += m * num_topk * 8                # int64
        input_topk_weights_off = off
        off += m * num_topk * 4                # float32

        l1_token_off = off
        off += pool_tokens * hidden
        l1_sf_off = off
        off += padded_sf_pool * (hidden // 32)
        l1_topk_weights_off = off
        off += pool_tokens * 4

        l2_token_off = off
        off += pool_tokens * ih
        l2_sf_off = off
        off += padded_sf_pool * (ih // 32)

        combine_token_off = off
        off += num_topk * m * (hidden * 2)     # bf16 combine staging

        total_bytes = off

        return _MegaMoELayout(
            barrier_off=barrier_off,
            expert_send_count_off=expert_send_count_off,
            expert_recv_count_off=expert_recv_count_off,
            expert_recv_count_sum_off=expert_recv_count_sum_off,
            l1_arrival_count_off=l1_arrival_count_off,
            l2_arrival_mask_off=l2_arrival_mask_off,
            src_token_topk_idx_off=src_token_topk_idx_off,
            token_src_metadata_off=token_src_metadata_off,
            workspace_bytes=workspace_bytes,
            input_token_off=input_token_off,
            input_sf_off=input_sf_off,
            input_topk_idx_off=input_topk_idx_off,
            input_topk_weights_off=input_topk_weights_off,
            l1_token_off=l1_token_off,
            l1_sf_off=l1_sf_off,
            l1_topk_weights_off=l1_topk_weights_off,
            l2_token_off=l2_token_off,
            l2_sf_off=l2_sf_off,
            combine_token_off=combine_token_off,
            total_bytes=total_bytes,
        )


def get_symm_buffer_bytes_for_mega_moe(world_size: int, num_experts: int,
                                       num_max_tokens_per_rank: int, num_topk: int,
                                       hidden: int, intermediate_hidden: int,
                                       use_fp8_dispatch: bool = True,
                                       activation: str = "swiglu") -> int:
    """Parity helper for ``_C.get_symm_buffer_size_for_mega_moe`` (size only).

    Returns the total symmetric-buffer byte count for the given geometry.
    """
    cfg = MegaMoEIntraNodeConfig(
        rank=0, world_size=world_size, num_experts=num_experts,
        num_topk=num_topk, hidden=hidden, intermediate_hidden=intermediate_hidden,
        num_max_tokens_per_rank=num_max_tokens_per_rank,
        use_fp8_dispatch=use_fp8_dispatch, activation=activation,
    )
    return _MegaMoELayout.build(cfg).total_bytes


class FlyDSLMegaMoEIntraNodeOp:
    """Intra-node mega_moe op (host surface).

    Owns the mori symmetric buffer and exposes DeepGEMM-parity input
    views (``x``, ``x_sf``, ``topk_idx``, ``topk_weights``) plus the
    L1/L2 activation pools. The caller copies inputs into the views, then
    calls ``fp8_fp4_mega_moe(...)``.
    """

    def __init__(self, config: MegaMoEIntraNodeConfig):
        self.cfg = config
        self._check_config()
        self._dev = torch.device("cuda", config.rank)
        self._layout = _MegaMoELayout.build(config)

        self._alloc_buffer()
        ms.shmem_barrier_all()
        self._build_peer_base()
        self._build_views()

        # Lazy two-stage JIT caches for the single fused mega_moe kernel
        # (geometry is baked into the builder, so a single "mega_moe" key
        # suffices); first stage caches the jit fn, second the compiled.
        self._mega_moe_jit_cache: Dict[Any, Any] = {}
        self._mega_moe_compiled_cache: Dict[Any, Any] = {}

        # fx handles reused across launches.
        self._fx_local_base = fx.Int64(self.buffer.data_ptr())
        self._fx_peer_base = fx.Int64(self._peer_base.data_ptr())

    # ---- allocation / wiring ------------------------------------------
    def _alloc_buffer(self):
        # Single int8 symmetric region; all segments are offsets into it.
        # mori_shmem_create_tensor returns uninitialized memory, so zero
        # the counters/signals the kernel reads before its first write.
        self.buffer = mori_shmem_create_tensor((self._layout.total_bytes,), torch.int8)
        self.buffer.zero_()

    def _build_peer_base(self):
        npes = self.cfg.world_size
        r = self.cfg.rank
        self._peer_base = torch.zeros(npes, dtype=torch.int64, device=self._dev)
        head = self.buffer.data_ptr()
        for pe in range(npes):
            self._peer_base[pe] = ms.shmem_ptr_p2p(head, r, pe)

    def _seg(self, off: int, nbytes: int, dtype: torch.dtype, shape):
        """Contiguous typed view of a byte segment of ``self.buffer``."""
        sub = self.buffer[off:off + nbytes]
        if dtype != torch.int8:
            sub = sub.view(dtype)
        return sub.view(*shape)

    def _seg_sf_mmajor(self, off: int, rows: int, cols: int):
        """M-major (column-major) SF view: element [t, k] lives at
        ``base + t + k * rows`` (int32 units). Mirrors DeepGEMM's
        ``l1_acts_sf`` / ``l2_acts_sf`` strides ``{1, padded_pool}``."""
        nbytes = rows * cols * 4
        flat = self.buffer[off:off + nbytes].view(torch.int32)
        return torch.as_strided(flat, size=(rows, cols), stride=(1, rows))

    def _build_views(self):
        cfg = self.cfg
        L = self._layout
        m = cfg.aligned_num_max_tokens_per_rank
        hidden = cfg.hidden
        ih = cfg.intermediate_hidden
        k = cfg.num_topk
        pool = cfg.num_max_pool_tokens
        padded_sf = cfg.num_max_padded_sf_pool_tokens

        # Input buffers (DeepGEMM slice order: x, x_sf, topk_idx,
        # topk_weights, l1_acts, l1_acts_sf, l2_acts, l2_acts_sf).
        # NOTE: x_sf is K-major (contiguous), l1/l2 SF are M-major.
        self.x = self._seg(L.input_token_off, m * hidden, _FP8_DTYPE, (m, hidden))
        self.x_sf = self._seg(L.input_sf_off, m * (hidden // 32), torch.int32, (m, hidden // 128))
        self.topk_idx = self._seg(L.input_topk_idx_off, m * k * 8, torch.int64, (m, k))
        self.topk_weights = self._seg(L.input_topk_weights_off, m * k * 4, torch.float32, (m, k))

        self.l1_acts = self._seg(L.l1_token_off, pool * hidden, _FP8_DTYPE, (pool, hidden))
        self.l1_acts_sf = self._seg_sf_mmajor(L.l1_sf_off, padded_sf, hidden // 128)
        self.l1_topk_weights = self._seg(L.l1_topk_weights_off, pool * 4, torch.float32, (pool,))
        self.l2_acts = self._seg(L.l2_token_off, pool * ih, _FP8_DTYPE, (pool, ih))
        self.l2_acts_sf = self._seg_sf_mmajor(L.l2_sf_off, padded_sf, ih // 128)

        # Workspace counter views (kernel-internal; also read by the
        # debug interface). uint64 counts surface as int64 (torch lacks
        # uint64); the values fit positive int64.
        ne = cfg.num_experts
        epr = cfg.num_experts_per_rank
        self.expert_send_count = self._seg(L.expert_send_count_off, ne * 8, torch.int64, (ne,))
        self.expert_recv_count = self._seg(L.expert_recv_count_off, ne * 8, torch.int64, (ne,))
        self.expert_recv_count_sum = self._seg(L.expert_recv_count_sum_off, epr * 8, torch.int64, (epr,))
        self.token_src_metadata = self._seg(
            L.token_src_metadata_off, pool * _TOKEN_SRC_METADATA_BYTES, torch.int32, (pool, 3)
        )

    # ---- validation ----------------------------------------------------
    def _check_config(self):
        cfg = self.cfg
        if not isinstance(cfg.rank, int) or cfg.rank < 0:
            raise ValueError(f"rank must be a non-negative int, got {cfg.rank!r}")
        if not isinstance(cfg.world_size, int) or cfg.world_size <= 0:
            raise ValueError(f"world_size must be a positive int, got {cfg.world_size!r}")
        if cfg.rank >= cfg.world_size:
            raise ValueError(f"rank({cfg.rank}) must be < world_size({cfg.world_size})")
        if cfg.world_size > _MAX_INTRANODE_NPES:
            raise ValueError(
                f"world_size={cfg.world_size} exceeds intranode limit "
                f"_MAX_INTRANODE_NPES={_MAX_INTRANODE_NPES}; use an inter-node op"
            )
        if cfg.num_experts <= 0:
            raise ValueError(f"num_experts must be positive, got {cfg.num_experts}")
        if cfg.num_experts % cfg.world_size != 0:
            raise ValueError(
                f"num_experts({cfg.num_experts}) must be divisible by "
                f"world_size({cfg.world_size})"
            )
        if cfg.num_topk <= 0:
            raise ValueError(f"num_topk must be positive, got {cfg.num_topk}")
        if cfg.hidden <= 0 or cfg.intermediate_hidden <= 0:
            raise ValueError(
                f"hidden/intermediate_hidden must be positive, got "
                f"({cfg.hidden}, {cfg.intermediate_hidden})"
            )
        # SF granularity (gran_k=128) and UTCCP SF transpose require these.
        if cfg.hidden % 128 != 0 or cfg.intermediate_hidden % 128 != 0:
            raise ValueError(
                f"hidden({cfg.hidden}) and intermediate_hidden({cfg.intermediate_hidden}) "
                "must be multiples of 128"
            )
        if cfg.num_max_tokens_per_rank <= 0:
            raise ValueError(f"num_max_tokens_per_rank must be positive, got {cfg.num_max_tokens_per_rank}")
        if not cfg.use_fp8_dispatch:
            raise ValueError("only use_fp8_dispatch=True is supported (DeepGEMM parity)")
        if cfg.activation not in _SUPPORTED_ACTIVATIONS:
            raise ValueError(
                f"activation={cfg.activation!r} not supported. Supported: {_SUPPORTED_ACTIVATIONS}"
            )
        # SF pool token count must be a multiple of 4 (DeepGEMM assert).
        if cfg.num_max_padded_sf_pool_tokens % 4 != 0:
            raise ValueError(
                f"num_max_padded_sf_pool_tokens={cfg.num_max_padded_sf_pool_tokens} "
                "must be a multiple of 4"
            )

    def _check_tensor_device(self, name, t):
        if not torch.is_tensor(t):
            raise TypeError(f"{name} must be a torch.Tensor, got {type(t)}")
        if not t.is_cuda:
            raise ValueError(f"{name} must live on CUDA, got device={t.device}")
        if t.device.index != self.cfg.rank:
            raise ValueError(
                f"{name}.device={t.device} does not match cfg.rank={self.cfg.rank} "
                f"(expected cuda:{self.cfg.rank})"
            )

    def _check_call_inputs(self, y, l1_weights, l2_weights,
                           cumulative_local_expert_recv_stats, recipe, activation,
                           activation_clamp):
        cfg = self.cfg
        self._check_tensor_device("y", y)
        if y.dim() != 2:
            raise ValueError(f"y must be 2-D (num_tokens, hidden), got shape {tuple(y.shape)}")
        num_tokens = y.shape[0]
        if num_tokens > cfg.aligned_num_max_tokens_per_rank:
            raise ValueError(
                f"y rows={num_tokens} exceeds aligned num_max_tokens_per_rank="
                f"{cfg.aligned_num_max_tokens_per_rank}"
            )
        if y.shape[1] != cfg.hidden:
            raise ValueError(f"y.shape[1]={y.shape[1]} != hidden={cfg.hidden}")

        rm, rn, rk = recipe
        if (rm, rn, rk) != (1, 1, 32):
            raise ValueError(f"recipe must be (1, 1, 32), got {recipe}")
        if activation not in _SUPPORTED_ACTIVATIONS:
            raise ValueError(f"activation={activation!r} not supported. Supported: {_SUPPORTED_ACTIVATIONS}")
        # DeepGEMM parity: activation_clamp defaults to +inf (disabled) and
        # must be non-negative when provided.
        if activation_clamp is not None and activation_clamp < 0:
            raise ValueError(f"activation_clamp must be non-negative, got {activation_clamp}")

        for name, wt in (("l1_weights", l1_weights), ("l2_weights", l2_weights)):
            if not (isinstance(wt, (tuple, list)) and len(wt) == 2):
                raise ValueError(f"{name} must be a (weights, weights_sf) tuple, got {type(wt)}")
            self._check_tensor_device(f"{name}[0]", wt[0])
            self._check_tensor_device(f"{name}[1]", wt[1])

        if cumulative_local_expert_recv_stats is not None:
            s = cumulative_local_expert_recv_stats
            self._check_tensor_device("cumulative_local_expert_recv_stats", s)
            if s.dtype != torch.int32:
                raise ValueError(f"cumulative_local_expert_recv_stats.dtype={s.dtype} must be int32")
            if s.numel() != cfg.num_experts_per_rank:
                raise ValueError(
                    f"cumulative_local_expert_recv_stats.numel()={s.numel()} != "
                    f"num_experts_per_rank={cfg.num_experts_per_rank}"
                )

    # ---- public API (DeepGEMM parity) ---------------------------------
    @staticmethod
    def transform_weights_for_mega_moe(l1_weights, l2_weights):
        """Parity stub for ``transform_weights_for_mega_moe``.

        DeepGEMM does two things: (1) interleave gate/up at granularity 8,
        and (2) transpose the weight SF for UTCCP. Step (2) targets the
        NVIDIA TMEM/UTCCP layout and does NOT apply to gfx950: the FlyDSL
        grouped GEMM rearranges scales in-kernel at load time (see
        ``mixed_moe_gemm_2stage.py`` ``_rearrange_a_scale`` /
        ``_rearrange_b_scale`` and its ``gate_up_interleave`` mode), so
        the host-side weight/SF layout must follow whatever the gfx950
        mega compute kernel ends up consuming.

        That kernel is still stubbed, so this stays a stub until the
        compute-phase weight/SF layout is finalized (avoids committing to
        a wrong, NV-specific transform). The dispatch phase does not
        consume transformed weights.
        """
        raise NotImplementedError(
            "transform_weights_for_mega_moe is not implemented yet: the "
            "gfx950 weight/SF layout is decided by the (still-stubbed) "
            "compute kernel, and DeepGEMM's UTCCP SF transpose does not "
            "apply on AMD. This milestone covers the host surface + dispatch."
        )

    def fp8_fp4_mega_moe(self, y: torch.Tensor,
                         l1_weights: Tuple[torch.Tensor, torch.Tensor],
                         l2_weights: Tuple[torch.Tensor, torch.Tensor],
                         cumulative_local_expert_recv_stats: Optional[torch.Tensor] = None,
                         recipe: Tuple[int, int, int] = (1, 1, 32),
                         activation: str = "swiglu",
                         activation_clamp: Optional[float] = None,
                         fast_math: bool = True):
        """Run the mega_moe op. Signature mirrors DeepGEMM's
        ``deep_gemm.mega.fp8_fp4_mega_moe`` (minus ``sym_buffer``, which
        the op owns).

        Milestone scope: only the dispatch phase runs; compute warps are
        stubbed and ``y`` is not yet populated with final results.
        """
        self._check_call_inputs(
            y, l1_weights, l2_weights,
            cumulative_local_expert_recv_stats, recipe, activation,
            activation_clamp,
        )
        num_tokens = int(y.shape[0])
        # TEMPORARY: host-side counter reset. Moves into the kernel tail
        # once the dispatch kernel lands (plan item kernel-reset-counters).
        self._reset_dispatch_counters(cumulative_local_expert_recv_stats)
        ms.shmem_barrier_all()

        stream = torch.cuda.current_stream()
        stats_ptr = (
            cumulative_local_expert_recv_stats.data_ptr()
            if cumulative_local_expert_recv_stats is not None else 0
        )

        mega_moe_fn = self._get_mega_moe_jit()
        mega_moe_compiled = self._mega_moe_compiled_cache.get("mega_moe")
        if mega_moe_compiled is None:
            args = (
                self._fx_local_base,
                self._fx_peer_base,
                fx.Int64(stats_ptr),
                num_tokens,
                stream,
            )
            mega_moe_compiled = flyc.compile(mega_moe_fn, *args)
            self._mega_moe_compiled_cache["mega_moe"] = mega_moe_compiled
        else:
            # Persistent pointers (local/peer base) stay as their fx
            # handles; only the per-call ``stats_ptr`` is passed raw.
            mega_moe_compiled(self._fx_local_base, self._fx_peer_base, stats_ptr, num_tokens, stream)

    def _reset_dispatch_counters(self, cumulative_local_expert_recv_stats):
        """TEMPORARY host stopgap: zero the per-call dispatch counters/signals.

        This will be REMOVED once the dispatch kernel lands. DeepGEMM
        resets these in the kernel tail behind a device-side cross-rank
        barrier (``sm100_fp8_fp4_mega_moe.cuh:587-642``), which is the
        target design (plan item ``kernel-reset-counters``). The kernel
        does not exist yet, and there is no device-side cross-rank
        barrier on the host-only path, so we zero on the host before the
        ``shmem_barrier_all()``.

        NOTE: this intentionally only covers the cross-rank counters
        (barrier signals, ``expert_send_count``, ``expert_recv_count``,
        ``expert_recv_count_sum``). It deliberately does NOT extend to
        ``l1_arrival_count`` / ``l2_arrival_mask``: those are left clean
        by the one-time ``_alloc_buffer`` ``zero_()`` and will be reset
        per-call in the kernel tail (only the used ``num_recv_m_blocks``)
        once the kernel exists. Do not widen this range as a "fix" -- the
        correct fix is to move the whole reset into the kernel.
        """
        L = self._layout
        self.buffer[L.barrier_off:L.expert_recv_count_sum_off + self.cfg.num_experts_per_rank * 8].zero_()
        if cumulative_local_expert_recv_stats is not None:
            cumulative_local_expert_recv_stats.zero_()

    def _get_mega_moe_jit(self):
        """Lazy-jit the mega_moe kernel (geometry baked into the builder).

        The kernel is a single fused, warp-specialized kernel (dispatch
        is just its currently-implemented phase). The builder lives in
        ``mega_moe_intranode_kernel`` and is imported lazily so the host
        module loads even before the kernel is written (host-only
        milestone); this is the only deviation from the module-top import
        style of ``dispatch_combine_intranode_op``."""
        if "mega_moe" not in self._mega_moe_jit_cache:
            try:
                from .mega_moe_intranode_kernel import make_mega_moe_jit
            except ImportError as exc:
                raise NotImplementedError(
                    "mega_moe kernel is not implemented yet "
                    "(host-only milestone). Buffer layout, views, and "
                    "debug_get_dispatch_output() are available without it."
                ) from exc

            cfg = self.cfg
            self._mega_moe_jit_cache["mega_moe"] = make_mega_moe_jit(
                rank=cfg.rank,
                world_size=cfg.world_size,
                num_experts=cfg.num_experts,
                num_topk=cfg.num_topk,
                hidden=cfg.hidden,
                intermediate_hidden=cfg.intermediate_hidden,
                num_max_tokens_per_rank=cfg.aligned_num_max_tokens_per_rank,
                layout=self._layout,
            )
        return self._mega_moe_jit_cache["mega_moe"]

    # ---- temporary single-phase validation interface ------------------
    def debug_get_dispatch_output(self) -> Dict[str, torch.Tensor]:
        """Snapshot the dispatch pull results for single-phase checking.

        Returns clones (host sync first) of the L1 token pool, its
        M-major SF, per-token weights, source metadata, and the
        per-expert receive counts. The test harness slices these against
        a torch reference dispatcher.
        """
        torch.cuda.synchronize()
        epr = self.cfg.num_experts_per_rank
        recv_sum = self.expert_recv_count_sum[:epr].clone()
        return {
            "l1_acts": self.l1_acts.clone(),
            "l1_acts_sf": self.l1_acts_sf.clone(),
            "l1_topk_weights": self.l1_topk_weights.clone(),
            "token_src_metadata": self.token_src_metadata.clone(),
            "expert_recv_count_sum": recv_sum,
            "expert_recv_count": self.expert_recv_count.clone(),
            # Synthesized from this call's recv_sum (== the real cumulative
            # accumulator for a single dispatch); the user-passed stats
            # tensor is accumulated in-kernel once the kernel lands.
            "cumulative_local_expert_recv_stats": recv_sum.to(torch.int32),
        }

    def destroy(self):
        # Drop every view that references the symmetric buffer storage so
        # it can be freed once ``self.buffer`` is released.
        self.buffer = None
        self._peer_base = None
        self.x = self.x_sf = self.topk_idx = self.topk_weights = None
        self.l1_acts = self.l1_acts_sf = self.l1_topk_weights = None
        self.l2_acts = self.l2_acts_sf = None
        self.expert_send_count = self.expert_recv_count = None
        self.expert_recv_count_sum = self.token_src_metadata = None
