"""Token-local dynamic mixing of contiguous groups of 64 channels."""

import os

import torch
from torch import nn


class ChannelMixer(nn.Module):
    """Mix local groups of 64 scalar values using input-dependent weights.

    The default projects Q and K separately from each group into 32 features.
    With global_keys=True, Q remains local and each token's full 512 features
    supply a single set of 64 keys shared by all eight groups. The alternative
    uses 54 features for Q and K. Neither variant mixes values across groups.
    """

    def __init__(self, backend=None, *, global_keys=False):
        super().__init__()
        self.backend = backend if backend is not None else os.environ.get("CHANNEL_MIXER_BACKEND", "auto")
        if self.backend not in {"auto", "eager", "triton", "sdpa"}:
            raise ValueError("ChannelMixer backend must be auto, eager, triton, or sdpa")
        self.head_dim = 54 if global_keys else 32
        self.groups_per_key = 8 if global_keys else 1
        self.q_proj = nn.Linear(64, 64 * self.head_dim, bias=False)
        self.k_proj = nn.Linear(64 * self.groups_per_key, 64 * self.head_dim, bias=False)
        for proj in (self.q_proj, self.k_proj):
            nn.init.normal_(proj.weight, std=proj.in_features**-0.5)

    def forward(self, hidden):
        if hidden.ndim == 0 or hidden.shape[-1] == 0 or hidden.shape[-1] % 64:
            raise ValueError("ChannelMixer requires a final dimension that is a positive multiple of 64")
        if self.groups_per_key > 1:
            if hidden.shape[-1] != self.k_proj.in_features:
                raise ValueError("The global-key channel mixer requires 512 features per token")
            if self.backend == "sdpa":
                raise RuntimeError("The SDPA channel backend supports local 32-dimensional keys only")
            # Bound the eager evaluation workspace for large batches without
            # changing attention or materializing a copy of K for each group.
            if (not torch.is_grad_enabled() and (self.backend == "eager" or not hidden.is_cuda)
                    and hidden.numel() > 256 * 512):
                chunks = hidden.reshape(-1, 512).split(256)
                return torch.cat([self._mix(chunk) for chunk in chunks]).reshape_as(hidden)
        return self._mix(hidden)

    def _mix(self, hidden):
        groups = hidden.reshape(-1, 64)
        queries = self.q_proj(groups).reshape(-1, 64, self.head_dim)
        key_inputs = groups if self.groups_per_key == 1 else hidden.reshape(-1, self.k_proj.in_features)
        keys = self.k_proj(key_inputs).reshape(-1, 64, self.head_dim)
        if self.backend in {"auto", "triton"} and groups.is_cuda:
            from channel_attention_triton import can_use_channel_attention, channel_attention

            if can_use_channel_attention(queries, keys, groups, groups_per_key=self.groups_per_key):
                return channel_attention(queries, keys, groups, groups_per_key=self.groups_per_key).reshape_as(hidden)
        if self.backend == "sdpa" and groups.is_cuda:
            from channel_attention_sdpa import channel_attention_sdpa

            return channel_attention_sdpa(queries, keys, groups, hidden.shape[-1] // 64).reshape_as(hidden)
        if self.backend in {"triton", "sdpa"}:
            raise RuntimeError(f"The {self.backend} channel attention backend is unavailable for these inputs")
        # Fold all query rows sharing one K into the row axis of one batched
        # matrix multiplication. Every key matrix stays local to its token.
        query_rows = queries.reshape(-1, self.groups_per_key * 64, self.head_dim)
        scores = torch.bmm(query_rows, keys.transpose(1, 2)).reshape(-1, 64, 64) * (self.head_dim**-0.5)
        weights = scores.softmax(dim=-1)
        values = groups.unsqueeze(-1).to(weights.dtype)
        return torch.bmm(weights, values).reshape_as(hidden)
