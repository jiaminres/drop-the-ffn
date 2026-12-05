"""Global causal GPT-Neo row attention with RoPE on each head's full Q and K."""

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import AutoModelForCausalLM
from transformers.cache_utils import DynamicCache
from transformers.masking_utils import create_causal_mask
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_outputs import BaseModelOutputWithPast


ROPE_THETA = 10_000.0


def rotary_angles(position_ids, head_dim):
    """FP32 sine and cosine shared by all heads and layers in this forward."""
    indices = torch.arange(0, head_dim, 2, device=position_ids.device, dtype=torch.float32)
    frequencies = ROPE_THETA ** (-indices / head_dim)
    angles = position_ids.float().unsqueeze(-1) * frequencies
    return angles.cos().unsqueeze(1), angles.sin().unsqueeze(1)


def rotate_pairs(tensor, cos, sin):
    even, odd = tensor.float().unflatten(-1, (-1, 2)).unbind(-1)
    return torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1).flatten(-2).to(tensor.dtype)


class RotaryRowAttention(nn.Module):
    def __init__(self, attention):
        super().__init__()
        self.attention = attention
        self.attention_type = attention.attention_type
        self.backend = "online"

    def forward(self, hidden, angles, mask, cache, output_attentions=True):
        attn = self.attention
        query = attn._split_heads(attn.q_proj(hidden), attn.num_heads, attn.head_dim)
        key = attn._split_heads(attn.k_proj(hidden), attn.num_heads, attn.head_dim)
        value = attn._split_heads(attn.v_proj(hidden), attn.num_heads, attn.head_dim)
        query = rotate_pairs(query, *angles)
        key = rotate_pairs(key, *angles)
        if cache is not None:
            key, value = cache.update(key, value, attn.layer_id)
        if (self.backend == "online" and not output_attentions and mask is None and cache is None
                and self.attention_type == "global" and query.is_cuda
                and query.dtype in (torch.bfloat16, torch.float16)):
            # GPT-Neo's logits are unscaled. Only allow tiled kernels so neither pass
            # stores a per-head sequence-by-sequence score or probability tensor.
            with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION,
                              SDPBackend.CUDNN_ATTENTION]):
                output = F.scaled_dot_product_attention(
                    query, key, value, scale=1.0, is_causal=True,
                    dropout_p=attn.attn_dropout.p if self.training else 0.0,
                )
            weights = None
        else:
            # Includes explicit padding/bias masks and bottom-right-aligned cached decoding.
            output, weights = attn._attn(query, key, value, mask)
        output = attn._merge_heads(output, attn.num_heads, attn.head_dim)
        return attn.resid_dropout(attn.out_proj(output)), weights if output_attentions else None


class RotaryBlock(GradientCheckpointingLayer):
    def __init__(self, block):
        super().__init__()
        self.ln_1 = block.ln_1
        self.attn = RotaryRowAttention(block.attn.attention)
        self.ln_2 = block.ln_2
        self.mlp = block.mlp

    def forward(self, hidden, angles, mask, cache, output_attentions=True):
        attention, weights = self.attn(self.ln_1(hidden), angles, mask, cache, output_attentions)
        hidden = hidden + attention
        return hidden + self.mlp(self.ln_2(hidden)), weights


class RotaryBackbone(nn.Module):
    """Pass position angles explicitly to the blocks for both training and cached decoding."""

    def __init__(self, backbone):
        super().__init__()
        self.config = backbone.config
        self.wte = backbone.wte
        self.drop = backbone.drop
        self.h = nn.ModuleList(RotaryBlock(block) for block in backbone.h)
        self.ln_f = backbone.ln_f
        self.gradient_checkpointing = False

    def get_input_embeddings(self):
        return self.wte

    def set_input_embeddings(self, embeddings):
        self.wte = embeddings

    def forward(self, input_ids=None, past_key_values=None, attention_mask=None, token_type_ids=None,
                position_ids=None, inputs_embeds=None, use_cache=None, output_attentions=None,
                output_hidden_states=None, return_dict=None, **kwargs):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Supply exactly one of input_ids and inputs_embeds")
        hidden = self.wte(input_ids) if inputs_embeds is None else inputs_embeds
        if token_type_ids is not None:
            hidden = hidden + self.wte(token_type_ids)
        hidden = self.drop(hidden)
        use_cache = self.config.use_cache if use_cache is None else use_cache
        if self.training and self.gradient_checkpointing:
            use_cache = False
        if use_cache and past_key_values is None:
            past_key_values = DynamicCache(config=self.config)
        if position_ids is None:
            length = hidden.shape[1]
            if attention_mask is not None and attention_mask.ndim == 2:
                # A left-padded prompt starts its real tokens at position zero.
                positions = attention_mask.long().cumsum(-1) - 1
                position_ids = positions.clamp_min(0)[:, -length:]
            else:
                offset = past_key_values.get_seq_length() if past_key_values is not None else 0
                position_ids = (torch.arange(length, device=hidden.device) + offset).unsqueeze(0)
        position_ids = position_ids.reshape(-1, hidden.shape[1])
        # Cache order and the caller's mask determine visibility. A gap in
        # explicit rotary position IDs does not start a new attention window.
        # Both paths implement plain causal attention internally. Packed training
        # needs no dense mask allocation; special masks and caches retain HF's semantics.
        mask = None
        if attention_mask is not None or past_key_values is not None:
            mask = create_causal_mask(config=self.config, inputs_embeds=hidden, attention_mask=attention_mask,
                                      past_key_values=past_key_values)
        angles = rotary_angles(position_ids, self.config.hidden_size // self.config.num_heads)
        output_hidden_states = self.config.output_hidden_states if output_hidden_states is None else output_hidden_states
        output_attentions = self.config.output_attentions if output_attentions is None else output_attentions
        states = [] if output_hidden_states else None
        attentions = [] if output_attentions else None
        for block in self.h:
            if states is not None:
                states.append(hidden)
            hidden, weights = block(hidden, angles, mask, past_key_values, output_attentions)
            if attentions is not None:
                attentions.append(weights)
        hidden = self.ln_f(hidden)
        if states is not None:
            states.append(hidden)
        output = BaseModelOutputWithPast(last_hidden_state=hidden, past_key_values=past_key_values,
                                         hidden_states=tuple(states) if states is not None else None,
                                         attentions=tuple(attentions) if attentions is not None else None)
        return_dict = self.config.return_dict if return_dict is None else return_dict
        return output if return_dict else output.to_tuple()


def build_global_rope_model(config):
    """Construct global masks before initialization, then replace learned positions with RoPE."""
    if config.hidden_size % config.num_heads or (config.hidden_size // config.num_heads) % 2:
        raise ValueError("RoPE requires every attention head to have an even width")
    config.attention_types = [[["global"], config.num_layers]]
    config.attention_layers = config.expand_attention_types_params(config.attention_types)
    model = AutoModelForCausalLM.from_config(config, attn_implementation="eager")
    model.transformer = RotaryBackbone(model.transformer)
    return model
