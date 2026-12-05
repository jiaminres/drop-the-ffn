"""Fused 256-slot column attention with 54-dimensional keys shared across eight groups.

Score and probability tiles stay on chip. Backward reconstructs
them from Q, K and one FP32 normalization value per row. The mixer can replay
its Q projection for this step. One backward program
owns a key matrix and accumulates its gradient across all associated query
groups in FP32. Only first-order autograd is supported.
"""

import torch
from torch.autograd.function import once_differentiable
from torch.nn import functional as F

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None

TRITON_AVAILABLE = triton is not None


if TRITON_AVAILABLE:
    @triton.jit
    def _centered_scores(q, k, SCALE: tl.constexpr):
        # Match the two BF16 outputs from eager bmm and scalar multiply.
        dot = tl.dot(q, tl.trans(k), out_dtype=tl.float32).to(tl.bfloat16)
        scores = (dot.to(tl.float32) * SCALE).to(tl.bfloat16).to(tl.float32)
        return scores - tl.max(scores, axis=1)[:, None]

    @triton.jit
    def _forward(Q, K, V, Y, SHIFTED_LSE, SAVE_STATS: tl.constexpr,
                 DIM: tl.constexpr, GROUPS_PER_KEY: tl.constexpr,
                 SLOTS: tl.constexpr, ROW_TILE: tl.constexpr):
        group = tl.program_id(0).to(tl.int64)
        row = tl.program_id(1) * ROW_TILE + tl.arange(0, ROW_TILE)
        col = tl.arange(0, SLOTS)
        feature = tl.arange(0, triton.next_power_of_2(DIM))
        valid = feature[None, :] < DIM
        q = tl.load(Q + (group * SLOTS + row[:, None]) * DIM + feature[None, :], valid, other=0.0)
        k = tl.load(K + ((group // GROUPS_PER_KEY) * SLOTS + col[:, None]) * DIM + feature[None, :],
                    valid, other=0.0)
        v = tl.load(V + group * SLOTS + col).to(tl.bfloat16).to(tl.float32)

        numerator = tl.exp(_centered_scores(q, k, DIM ** -0.5))
        denominator = tl.sum(numerator, axis=1)
        p = (numerator / denominator[:, None]).to(tl.bfloat16)
        y = tl.sum(p.to(tl.float32) * v[None, :], axis=1)
        tl.store(Y + group * SLOTS + row, y.to(tl.bfloat16))
        if SAVE_STATS:
            # logsumexp(scores - row_max) avoids cancellation for large logits.
            tl.store(SHIFTED_LSE + group * SLOTS + row, tl.log(denominator))

    @triton.jit
    def _scaled_score_gradient(p, dy, v, DIM: tl.constexpr, FP32_SOFTMAX: tl.constexpr):
        dp = (dy[:, None] * v[None, :]).to(tl.bfloat16).to(tl.float32)
        if not FP32_SOFTMAX:
            p = p.to(tl.bfloat16).to(tl.float32)
        weighted_dp = dp * p
        if not FP32_SOFTMAX:
            # Native BF16 CUDA softmax backward multiplies grad * output in BF16.
            weighted_dp = weighted_dp.to(tl.bfloat16).to(tl.float32)
        ds = (weighted_dp - p * tl.sum(weighted_dp, axis=1)[:, None]).to(tl.bfloat16)
        return (ds.to(tl.float32) * (DIM ** -0.5)).to(tl.bfloat16)

    @triton.jit
    def _backward(Q, K, V, SHIFTED_LSE, DY, DQ, DK, DV,
                  FP32_SOFTMAX: tl.constexpr, NEED_DQ: tl.constexpr,
                  NEED_DK: tl.constexpr, NEED_DV: tl.constexpr,
                  DIM: tl.constexpr, GROUPS_PER_KEY: tl.constexpr,
                  SLOTS: tl.constexpr, ROW_TILE: tl.constexpr):
        # One program owns one shared K. Each tile covers a subset of query
        # rows and all 256 keys, so every row has its full softmax denominator.
        token = tl.program_id(0).to(tl.int64)
        col = tl.arange(0, SLOTS)
        feature = tl.arange(0, triton.next_power_of_2(DIM))
        valid = feature[None, :] < DIM
        key_offsets = (token * SLOTS + col[:, None]) * DIM + feature[None, :]
        k = tl.load(K + key_offsets, valid, other=0.0)
        dk = tl.full((SLOTS, triton.next_power_of_2(DIM)), 0, tl.float32)
        for g in range(GROUPS_PER_KEY):
            group = token * GROUPS_PER_KEY + g
            if NEED_DQ or NEED_DK:
                v = tl.load(V + group * SLOTS + col).to(tl.bfloat16).to(tl.float32)
            dv = tl.full((SLOTS,), 0, tl.float32)
            for tile in range(SLOTS // ROW_TILE):
                row = tile * ROW_TILE + tl.arange(0, ROW_TILE)
                row_offsets = group * SLOTS + row
                q_offsets = row_offsets[:, None] * DIM + feature[None, :]
                q = tl.load(Q + q_offsets, valid, other=0.0)
                lse = tl.load(SHIFTED_LSE + row_offsets)
                p = tl.exp(_centered_scores(q, k, DIM ** -0.5)) * tl.exp(-lse)[:, None]
                dy = tl.load(DY + row_offsets).to(tl.float32)
                if NEED_DV:
                    dv += tl.sum(p.to(tl.bfloat16).to(tl.float32) * dy[:, None], axis=0)
                if NEED_DQ or NEED_DK:
                    d_dot = _scaled_score_gradient(p, dy, v, DIM, FP32_SOFTMAX)
                    if NEED_DQ:
                        dq = tl.dot(d_dot, k, out_dtype=tl.float32)
                        tl.store(DQ + q_offsets, dq.to(tl.bfloat16), valid)
                    if NEED_DK:
                        dk += tl.dot(tl.trans(d_dot), q, out_dtype=tl.float32)
            if NEED_DV:
                tl.store(DV + group * SLOTS + col, dv.to(tl.bfloat16))
        if NEED_DK:
            tl.store(DK + key_offsets, dk.to(tl.bfloat16), valid)


def can_use_channel_attention(q, k, v):
    """Check the fixed tile layout, dtypes, autocast mode and NVIDIA architecture."""
    if not TRITON_AVAILABLE or not q.is_cuda or torch.version.cuda is None:
        return False
    if (q.ndim != 3 or k.ndim != 3
            or q.shape[0] == 0
            or q.shape[1:] != (256, 54)
            or q.shape[0] != k.shape[0] * 8 or k.shape[1:] != q.shape[1:]
            or v.shape != q.shape[:2] or k.device != q.device or v.device != q.device
            or q.dtype != torch.bfloat16 or k.dtype != torch.bfloat16
            or not (q.is_contiguous() and k.is_contiguous() and v.is_contiguous())):
        return False
    if torch.is_autocast_enabled("cuda"):
        if torch.get_autocast_dtype("cuda") != torch.bfloat16 or v.dtype not in (torch.float32, torch.bfloat16):
            return False
    elif v.dtype != torch.bfloat16:
        return False
    return torch.cuda.get_device_capability(q.device)[0] >= 8


def _launch_forward(q, k, v, save_stats):
    y = torch.empty(q.shape[:2], device=q.device, dtype=torch.bfloat16)
    stats = torch.empty_like(y, dtype=torch.float32) if save_stats else None
    slots = q.shape[1]
    row_tile = 32
    with torch.cuda.device(q.device):
        _forward[(q.shape[0], slots // row_tile)](
            q, k, v, y, stats, SAVE_STATS=save_stats, DIM=q.shape[2], GROUPS_PER_KEY=8,
            SLOTS=slots, ROW_TILE=row_tile, num_warps=4)
    return y, stats


class _ChannelAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, fp32_softmax, query_projection):
        y, stats = _launch_forward(q, k, v, True)
        if query_projection is None:
            ctx.q_shape = None
            ctx.save_for_backward(k, v, stats, q)
        else:
            ctx.q_shape = q.shape
            ctx.save_for_backward(k, v, stats, *query_projection)
        ctx.fp32_softmax = fp32_softmax
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx, dy):
        k, v, stats, *query_state = ctx.saved_tensors
        if ctx.q_shape is None:
            q, = query_state
        else:
            # Replay only the BF16 GEMM, independently of the caller's current
            # autocast mode. dq follows the original projection's autograd edge.
            with torch.autocast("cuda", enabled=False):
                q = F.linear(*query_state).reshape(ctx.q_shape)
        need_dq, need_dk, need_dv = ctx.needs_input_grad[:3]
        dq = torch.empty_like(q) if need_dq else None
        dk = torch.empty_like(k) if need_dk else None
        dv = torch.empty_like(v) if need_dv else None
        with torch.cuda.device(q.device):
            _backward[(k.shape[0],)](
                q, k, v, stats, dy.contiguous(), dq, dk, dv, FP32_SOFTMAX=ctx.fp32_softmax,
                NEED_DQ=need_dq, NEED_DK=need_dk, NEED_DV=need_dv, DIM=q.shape[2],
                GROUPS_PER_KEY=8, SLOTS=256, ROW_TILE=32, num_warps=8)
        return dq, dk, dv, None, None


def channel_attention(q, k, v, *, query_projection=None):
    """Optionally replay Q from the exact BF16 (input, weight) used for its bias-free projection."""
    if not can_use_channel_attention(q, k, v):
        raise ValueError("Fused channel attention requires supported contiguous BF16 CUDA query/key/value layouts")
    if torch.is_grad_enabled() and (q.requires_grad or k.requires_grad or v.requires_grad):
        return _ChannelAttention.apply(q, k, v, torch.is_autocast_enabled("cuda"), query_projection)
    y, _ = _launch_forward(q, k, v, False)
    return y
