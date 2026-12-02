"""Optional native PyTorch fused attention for the 64-channel mixer.

Published CUDA kernels require an aligned value width. Zero-padding each scalar
value to 8 components leaves its first output component mathematically unchanged.
Fused BF16 accumulation can round differently from the eager matrix products.
"""

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel


_BACKENDS = {
    "cudnn": (SDPBackend.CUDNN_ATTENTION, torch.backends.cuda.can_use_cudnn_attention),
    "efficient": (SDPBackend.EFFICIENT_ATTENTION, torch.backends.cuda.can_use_efficient_attention),
}


def _layout(groups_per_token):
    # Both the batch and head grid dimensions must fit in 65535. Very wide
    # tokens can use one head per launch item; every group is independent.
    heads = groups_per_token if groups_per_token <= 65535 else 1
    batch_limit = min(65535, 65536 // heads)
    return heads, heads * batch_limit


def can_use_channel_attention_sdpa(q, k, v, groups_per_token, *, backend="cudnn"):
    """Check device, grouping and native backend eligibility without padding V."""
    if backend not in _BACKENDS:
        return False
    if (not q.is_cuda or q.device != k.device or q.device != v.device
            or q.dtype != torch.bfloat16 or k.dtype != q.dtype
            or v.dtype not in (torch.float32, torch.bfloat16)
            or q.ndim != 3 or q.shape[1:] != (64, 32) or k.shape != q.shape
            or v.shape != q.shape[:2] or not q.is_contiguous() or not k.is_contiguous()
            or not isinstance(groups_per_token, int) or groups_per_token < 1
            or not q.shape[0] or q.shape[0] % groups_per_token):
        return False
    if torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") != torch.bfloat16:
        return False

    heads, limit = _layout(groups_per_token)
    q4 = q[:limit].view(-1, heads, 64, 32)
    k4 = k[:limit].view_as(q4)
    # View an existing allocation with the shape and strides of the padded V.
    # The eligibility predicate inspects metadata only.
    v8 = q4.detach().view(-1)[:q4.numel() // 4].view(-1, heads, 64, 8)
    v8.requires_grad_(v.requires_grad)
    params = torch.backends.cuda.SDPAParams(q4, k4, v8, None, 0.0, False, False)
    _, eligible = _BACKENDS[backend]
    return eligible(params)


def channel_attention_sdpa(q, k, v, groups_per_token, *, backend="cudnn"):
    """Return BF16 [groups, 64] with autograd; select 'cudnn' or 'efficient'."""
    if not can_use_channel_attention_sdpa(q, k, v, groups_per_token, backend=backend):
        raise ValueError(f"Native {backend} SDPA is unavailable for the supplied channel groups")

    heads, limit = _layout(groups_per_token)
    chunks = []
    selected, _ = _BACKENDS[backend]
    with sdpa_kernel(selected):
        for start in range(0, q.shape[0], limit):
            q4 = q[start:start + limit].view(-1, heads, 64, 32)
            k4 = k[start:start + limit].view_as(q4)
            scalars = v[start:start + limit].to(q.dtype).reshape(-1, heads, 64, 1)
            padded = F.pad(scalars, (0, 7))
            output = F.scaled_dot_product_attention(q4, k4, padded, dropout_p=0.0)
            chunks.append(output[..., 0].reshape(-1, 64).contiguous())
    return chunks[0] if len(chunks) == 1 else torch.cat(chunks)
