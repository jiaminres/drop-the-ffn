"""Fused attention over 64 channels with local 32-wide or shared 54-wide keys.

The 64-by-64 score and probability tiles stay on chip. Backward reconstructs
them from Q, K and one FP32 normalization value per row. One backward program
owns a key matrix and accumulates its gradient across all associated query
groups in FP32. Only first-order autograd is supported.
"""

import torch
from torch.autograd.function import once_differentiable

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None

TRITON_AVAILABLE = triton is not None


if TRITON_AVAILABLE:
    @triton.jit
    def _centered_scores(q, k, SCALE: tl.constexpr = 0.1767766952966369):
        # Match the two BF16 outputs from eager bmm and scalar multiply.
        dot = tl.dot(q, tl.trans(k), out_dtype=tl.float32).to(tl.bfloat16)
        scores = (dot.to(tl.float32) * SCALE).to(tl.bfloat16).to(tl.float32)
        return scores - tl.max(scores, axis=1)[:, None]

    @triton.jit
    def _forward(Q, K, V, Y, SHIFTED_LSE, SAVE_STATS: tl.constexpr,
                 DIM: tl.constexpr = 32, GROUPS_PER_KEY: tl.constexpr = 1):
        group = tl.program_id(0).to(tl.int64)
        row = tl.arange(0, 64)
        feature = tl.arange(0, triton.next_power_of_2(DIM))
        offsets = row[:, None] * DIM + feature[None, :]
        valid = feature[None, :] < DIM
        q = tl.load(Q + group * (64 * DIM) + offsets, valid, other=0.0)
        k = tl.load(K + (group // GROUPS_PER_KEY) * (64 * DIM) + offsets, valid, other=0.0)
        v = tl.load(V + group * 64 + row).to(tl.bfloat16).to(tl.float32)

        numerator = tl.exp(_centered_scores(q, k, DIM ** -0.5))
        denominator = tl.sum(numerator, axis=1)
        p = (numerator / denominator[:, None]).to(tl.bfloat16)
        y = tl.sum(p.to(tl.float32) * v[None, :], axis=1)
        tl.store(Y + group * 64 + row, y.to(tl.bfloat16))
        if SAVE_STATS:
            # logsumexp(scores - row_max) avoids cancellation for large logits.
            tl.store(SHIFTED_LSE + group * 64 + row, tl.log(denominator))

    @triton.jit
    def _backward(Q, K, V, SHIFTED_LSE, DY, DQ, DK, DV,
                  FP32_SOFTMAX: tl.constexpr, NEED_DQ: tl.constexpr,
                  NEED_DK: tl.constexpr, NEED_DV: tl.constexpr,
                  DIM: tl.constexpr = 32, GROUPS_PER_KEY: tl.constexpr = 1):
        key_index = tl.program_id(0).to(tl.int64)
        row = tl.arange(0, 64)
        tile_dim: tl.constexpr = triton.next_power_of_2(DIM)
        feature = tl.arange(0, tile_dim)
        valid = feature[None, :] < DIM
        offsets = row[:, None] * DIM + feature[None, :]
        key_offsets = key_index * (64 * DIM) + offsets
        k = tl.load(K + key_offsets, valid, other=0.0)
        dk = tl.full((64, tile_dim), 0.0, tl.float32)
        for group_in_key in range(GROUPS_PER_KEY):
            group = key_index * GROUPS_PER_KEY + group_in_key
            query_offsets = group * (64 * DIM) + offsets
            short_offsets = group * 64 + row
            q = tl.load(Q + query_offsets, valid, other=0.0)
            shifted_lse = tl.load(SHIFTED_LSE + short_offsets)
            p = tl.exp(_centered_scores(q, k, DIM ** -0.5)) * tl.exp(-shifted_lse)[:, None]
            dy = tl.load(DY + short_offsets).to(tl.float32)
            if NEED_DV:
                dv = tl.sum(p.to(tl.bfloat16).to(tl.float32) * dy[:, None], axis=0)
                # Match the BF16 value matmul gradient, including for FP32 input values.
                tl.store(DV + short_offsets, dv.to(tl.bfloat16))
            if NEED_DQ or NEED_DK:
                v = tl.load(V + short_offsets).to(tl.bfloat16).to(tl.float32)
                dp = (dy[:, None] * v[None, :]).to(tl.bfloat16).to(tl.float32)
                if not FP32_SOFTMAX:
                    p = p.to(tl.bfloat16).to(tl.float32)
                weighted_dp = dp * p
                if not FP32_SOFTMAX:
                    # Native BF16 CUDA softmax backward multiplies grad * output in BF16.
                    weighted_dp = weighted_dp.to(tl.bfloat16).to(tl.float32)
                ds = (weighted_dp - p * tl.sum(weighted_dp, axis=1)[:, None]).to(tl.bfloat16)
                d_dot = (ds.to(tl.float32) * (DIM ** -0.5)).to(tl.bfloat16)
                if NEED_DQ:
                    dq = tl.dot(d_dot, k, out_dtype=tl.float32)
                    tl.store(DQ + query_offsets, dq.to(tl.bfloat16), valid)
                if NEED_DK:
                    dk += tl.dot(tl.trans(d_dot), q, out_dtype=tl.float32)
        if NEED_DK:
            tl.store(DK + key_offsets, dk.to(tl.bfloat16), valid)


def can_use_channel_attention(q, k, v, groups_per_key=1):
    """Check the fixed tile layout, dtypes, autocast mode and NVIDIA architecture."""
    if not TRITON_AVAILABLE or not q.is_cuda or torch.version.cuda is None:
        return False
    if (not isinstance(groups_per_key, int) or q.ndim != 3 or k.ndim != 3
            or q.shape[0] == 0 or q.shape[1] != 64
            or (q.shape[2], groups_per_key) not in ((32, 1), (54, 8))
            or q.shape[0] != k.shape[0] * groups_per_key or k.shape[1:] != q.shape[1:]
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


def _launch_forward(q, k, v, save_stats, groups_per_key=1):
    y = torch.empty(q.shape[:2], device=q.device, dtype=torch.bfloat16)
    stats = torch.empty_like(y, dtype=torch.float32) if save_stats else None
    with torch.cuda.device(q.device):
        _forward[(q.shape[0],)](q, k, v, y, stats, SAVE_STATS=save_stats,
                                DIM=q.shape[2], GROUPS_PER_KEY=groups_per_key, num_warps=4)
    return y, stats


class _ChannelAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, fp32_softmax, groups_per_key):
        y, stats = _launch_forward(q, k, v, True, groups_per_key)
        ctx.save_for_backward(q, k, v, stats)
        ctx.fp32_softmax = fp32_softmax
        ctx.groups_per_key = groups_per_key
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx, dy):
        q, k, v, stats = ctx.saved_tensors
        need_dq, need_dk, need_dv = ctx.needs_input_grad[:3]
        dq = torch.empty_like(q) if need_dq else None
        dk = torch.empty_like(k) if need_dk else None
        dv = torch.empty_like(v) if need_dv else None
        with torch.cuda.device(q.device):
            _backward[(k.shape[0],)](q, k, v, stats, dy.contiguous(), dq, dk, dv,
                                     FP32_SOFTMAX=ctx.fp32_softmax, NEED_DQ=need_dq,
                                     NEED_DK=need_dk, NEED_DV=need_dv, DIM=q.shape[2],
                                     GROUPS_PER_KEY=ctx.groups_per_key, num_warps=4)
        return dq, dk, dv, None, None


def channel_attention(q, k, v, groups_per_key=1):
    """Local 32-wide keys or a 54-wide key shared across eight contiguous query groups."""
    if not can_use_channel_attention(q, k, v, groups_per_key):
        raise ValueError("Fused channel attention requires supported contiguous BF16 CUDA query/key/value layouts")
    if torch.is_grad_enabled() and (q.requires_grad or k.requires_grad or v.requires_grad):
        return _ChannelAttention.apply(q, k, v, torch.is_autocast_enabled("cuda"), groups_per_key)
    y, _ = _launch_forward(q, k, v, False, groups_per_key)
    return y
