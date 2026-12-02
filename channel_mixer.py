"""Token-local dynamic mixing of contiguous groups of 64 channels."""

import os

import torch
from torch import nn


class ChannelMixer(nn.Module):
    """Map (..., hidden_size) to the same shape, independently for each group.

    The two learned projections are shared across tokens and groups within this
    module. Each maps a group's 64 activations to 64 vectors of dimension 32.
    Their scaled dot products produce a transient 64-by-64 matrix of scores.
    Row-wise softmax weights mix the original 64 scalar activations as values.
    """

    def __init__(self, backend=None):
        super().__init__()
        self.backend = backend if backend is not None else os.environ.get("CHANNEL_MIXER_BACKEND", "auto")
        if self.backend not in {"auto", "eager", "triton", "sdpa"}:
            raise ValueError("ChannelMixer backend must be auto, eager, triton, or sdpa")
        self.q_proj = nn.Linear(64, 64 * 32, bias=False)
        self.k_proj = nn.Linear(64, 64 * 32, bias=False)
        for proj in (self.q_proj, self.k_proj):
            nn.init.normal_(proj.weight, std=64**-0.5)

    def forward(self, hidden):
        if hidden.ndim == 0 or hidden.shape[-1] == 0 or hidden.shape[-1] % 64:
            raise ValueError("ChannelMixer requires a final dimension that is a positive multiple of 64")
        groups = hidden.reshape(-1, 64)
        queries = self.q_proj(groups).reshape(-1, 64, 32)
        keys = self.k_proj(groups).reshape(-1, 64, 32)
        if self.backend in {"auto", "triton"} and groups.is_cuda:
            from channel_attention_triton import can_use_channel_attention, channel_attention

            if can_use_channel_attention(queries, keys, groups):
                return channel_attention(queries, keys, groups).reshape_as(hidden)
        if self.backend == "sdpa" and groups.is_cuda:
            from channel_attention_sdpa import channel_attention_sdpa

            return channel_attention_sdpa(queries, keys, groups, hidden.shape[-1] // 64).reshape_as(hidden)
        if self.backend in {"triton", "sdpa"}:
            raise RuntimeError(f"The {self.backend} channel attention backend is unavailable for these inputs")
        scores = torch.bmm(queries, keys.transpose(1, 2)) * (32**-0.5)
        weights = scores.softmax(dim=-1)
        values = groups.unsqueeze(-1).to(weights.dtype)
        return torch.bmm(weights, values).reshape_as(hidden)
