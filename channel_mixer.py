"""Token-local dynamic mixing of contiguous groups of 64 channels."""

import torch
from torch import nn


class ChannelMixer(nn.Module):
    """Map (..., hidden_size) to the same shape, independently for each group.

    The two learned projections are shared across tokens and groups within this
    module. Each maps a group's 64 activations to 64 vectors of dimension 32.
    Their scaled dot products produce a transient 64-by-64 matrix of scores.
    Row-wise softmax weights mix the original 64 scalar activations as values.
    """

    def __init__(self):
        super().__init__()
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
        scores = torch.bmm(queries, keys.transpose(1, 2)) * (32**-0.5)
        weights = scores.softmax(dim=-1)
        values = groups.unsqueeze(-1).to(weights.dtype)
        return torch.bmm(weights, values).reshape_as(hidden)
