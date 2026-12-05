"""Token-local column attention over 256 learned slots per group."""

import os

import torch
from torch import nn
from torch.nn import functional as F


class ChannelMixer(nn.Module):
    """Eight groups of 64 input features query shared keys and scalar values.

    Each token supplies 256 keys and values. Concatenating the eight outputs
    gives 2,048 features, which the output projection maps back to 512.
    """

    slots = 256
    head_dim = 54
    groups_per_key = 8

    def __init__(self, backend=None, *, recompute_q=True):
        super().__init__()
        self.backend = backend if backend is not None else os.environ.get("CHANNEL_MIXER_BACKEND", "auto")
        if self.backend not in {"auto", "eager", "triton"}:
            raise ValueError("ChannelMixer backend must be auto, eager, or triton")
        self.recompute_q = recompute_q
        self.q_proj = nn.Linear(64, self.slots * self.head_dim, bias=False)
        self.k_proj = nn.Linear(512, self.slots * self.head_dim, bias=False)
        for proj in (self.q_proj, self.k_proj):
            nn.init.normal_(proj.weight, std=proj.in_features**-0.5)
        self.v_proj = nn.Linear(512, self.slots, bias=False)
        nn.init.normal_(self.v_proj.weight, std=self.v_proj.in_features**-0.5)
        self.o_proj = nn.Linear(self.groups_per_key * self.slots, 512, bias=False)
        nn.init.normal_(self.o_proj.weight, std=self.o_proj.in_features**-0.5)

    def forward(self, hidden):
        if hidden.ndim == 0 or hidden.shape[-1] != self.k_proj.in_features:
            raise ValueError("ChannelMixer requires 512 features per token")
        # Limit full 256 x 256 score matrices to 16 tokens at a time in eager evaluation.
        if (not torch.is_grad_enabled() and (self.backend == "eager" or not hidden.is_cuda)
                and hidden.numel() > 16 * 512):
            chunks = hidden.reshape(-1, 512).split(16)
            return torch.cat([self._mix(chunk) for chunk in chunks]).reshape_as(hidden)
        return self._mix(hidden)

    def _mix(self, hidden):
        mixed = self._attention(hidden)
        return self.o_proj(mixed.reshape(*hidden.shape[:-1], self.o_proj.in_features))

    def _attention(self, hidden):
        groups = hidden.reshape(-1, 64)
        key_inputs = hidden.reshape(-1, 512)
        keys = self.k_proj(key_inputs).reshape(-1, self.slots, self.head_dim)
        fused = self.backend in {"auto", "triton"} and groups.is_cuda
        query_projection = None
        if fused and self.recompute_q and torch.is_grad_enabled() and keys.dtype == torch.bfloat16:
            # The linear backward already needs these operands. Share their exact
            # BF16 storage with the attention backward, including under autocast.
            weight = self.q_proj.weight
            if (groups.dtype == weight.dtype == torch.bfloat16 or
                    (torch.is_autocast_enabled("cuda") and groups.dtype != torch.float64
                     and weight.dtype != torch.float64)):
                query_projection = (groups.to(torch.bfloat16), weight.to(torch.bfloat16))
        if query_projection is None:
            queries = self.q_proj(groups)
        else:
            queries = F.linear(*query_projection)
        queries = queries.reshape(-1, self.slots, self.head_dim)
        # Project once per token. Autograd sums the eight groups' value gradients.
        values = self.v_proj(key_inputs).repeat_interleave(self.groups_per_key, dim=0)
        if fused:
            from channel_attention_triton import can_use_channel_attention, channel_attention

            if can_use_channel_attention(queries, keys, values):
                return channel_attention(queries, keys, values, query_projection=query_projection)
        if self.backend == "triton":
            raise RuntimeError("The Triton channel attention backend is unavailable for these inputs")

        # Fold groups into the row axis so a single batched matmul can use the shared keys.
        query_rows = queries.reshape(-1, self.groups_per_key * self.slots, self.head_dim)
        scores = torch.bmm(query_rows, keys.transpose(1, 2)).reshape(-1, self.slots, self.slots)
        weights = (scores * (self.head_dim**-0.5)).softmax(dim=-1)
        return torch.bmm(weights, values.unsqueeze(-1).to(weights.dtype))
