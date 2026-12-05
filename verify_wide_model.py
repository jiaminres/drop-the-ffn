"""Verify the production 256-slot RoPE model on CPU or its fused mixer alone on CUDA."""

import argparse
from pathlib import Path

import torch

from channel_mixer import ChannelMixer
from rotary_row_attention import rotary_angles
from train_experiment import build_model


@torch.no_grad()
def check_row_masks(model):
    # Isolate each real row-attention module: position 257 must see token 0 in all 16 heads.
    length = 258
    positions = torch.arange(length)[None, :]
    hidden = torch.randn(1, length, 512)
    angles = rotary_angles(positions, 32)
    for block in model.transformer.h:
        _, weights = block.attn(hidden, angles, None, None)
        assert (weights[0, :, -1, 0] > 0).all(), "row attention still has a local window"
        assert weights.triu(1).count_nonzero() == 0, "row attention can see future tokens"


@torch.no_grad()
def check_cache(model):
    # Distinct position IDs in each row catch accidental sharing or ignoring a cache offset.
    ids = torch.tensor([[3, 8, 7, 4, 11, 5], [17, 9, 12, 10, 6, 14]])
    positions = torch.tensor([[2, 3, 5, 6, 8, 9], [0, 1, 2, 4, 6, 7]])
    mask = torch.ones_like(ids)
    full = model(ids, position_ids=positions, attention_mask=mask, use_cache=True, output_attentions=True)
    row = model.transformer.h[0]
    normed = row.ln_1(model.transformer.wte(ids))
    attn = row.attn.attention
    def heads(proj):
        return proj(normed).reshape(2, 6, 16, 32).transpose(1, 2)
    # Independent complex-number RoPE oracle for Q/K and the first layer's attention probabilities.
    frequencies = 10_000.0 ** (-torch.arange(0, 32, 2, dtype=torch.float64) / 32)
    phase = positions[:, None, :, None] * frequencies
    rotation = torch.polar(torch.ones_like(phase), phase)
    def rotated(proj):
        pairs = torch.view_as_complex(heads(proj).double().reshape(2, 16, 6, 16, 2).contiguous())
        return torch.view_as_real(pairs * rotation).flatten(-2).float()
    keys = rotated(attn.k_proj)
    first_cache = full.past_key_values.layers[0]
    torch.testing.assert_close(first_cache.keys, keys)
    torch.testing.assert_close(first_cache.values, heads(attn.v_proj))
    scores = rotated(attn.q_proj) @ keys.transpose(-1, -2)
    future = torch.ones((6, 6), dtype=torch.bool).triu(1)
    torch.testing.assert_close(full.attentions[0], scores.masked_fill(future, -torch.inf).softmax(-1))

    cache = None
    for start, end in ((0, 3), (3, 4), (4, 6)):
        partial = model(ids[:, start:end], past_key_values=cache, position_ids=positions[:, start:end],
                        attention_mask=mask[:, :end], use_cache=True)
        cache = partial.past_key_values
        torch.testing.assert_close(partial.logits, full.logits[:, start:end], atol=2e-5, rtol=2e-5)

    padded_mask = mask.clone()
    padded_mask[1, :2] = 0
    padded = model(ids, attention_mask=padded_mask, use_cache=False).logits[1, 2:]
    unpadded = model(ids[1:2, 2:], use_cache=False).logits[0]
    torch.testing.assert_close(padded, unpadded, atol=2e-5, rtol=2e-5)
    generation = dict(attention_mask=padded_mask, max_new_tokens=3, do_sample=False,
                      pad_token_id=model.config.eos_token_id)
    torch.testing.assert_close(model.generate(ids, use_cache=False, **generation),
                               model.generate(ids, use_cache=True, **generation))


def verify_model(model_dir):
    args = argparse.Namespace(model_dir=model_dir)
    model = build_model(args).eval()
    assert model.config.attention_layers == ["global"] * 8
    assert sum(p.numel() for p in model.parameters()) == 107_279_872
    assert model.get_output_embeddings().weight is model.get_input_embeddings().weight
    assert "transformer.wpe.weight" not in model.state_dict()
    for block in model.transformer.h:
        mixer = block.mlp
        assert mixer.q_proj.weight.shape == (256 * 54, 64)
        assert mixer.k_proj.weight.shape == (256 * 54, 512)
        assert mixer.v_proj.weight.shape == (256, 512)
        assert mixer.o_proj.weight.shape == (512, 2048)
    check_row_masks(model)
    check_cache(model)
    print("CPU passed: production shapes/count, global causal masks, Q/K rotations, V, cache, padding, generation")


def verify_cuda_mixer():
    # Only one real mixer and two tokens; keep comparison gradients on the host.
    mixer = ChannelMixer("eager").cuda()
    x = torch.randn(1, 2, 512, device="cuda", requires_grad=True)
    upstream = torch.randn_like(x, dtype=torch.bfloat16)
    inputs = {"hidden": x, **dict(mixer.named_parameters())}
    for backend, recompute in (("eager", False), ("triton", False), ("triton", True)):
        mixer.backend = backend
        mixer.recompute_q = recompute
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = mixer(x)
        grads = torch.autograd.grad(out, tuple(inputs.values()), upstream)
        results = {name: value.detach().cpu() for name, value in zip(("output", *inputs), (out, *grads))}
        del grads, out
        if backend == "eager":
            eager = results
        elif not recompute:
            saved = results
            for name, value in saved.items():
                reference = eager[name].float()
                diff = value.float() - reference
                relative_l2 = diff.norm() / reference.norm().clamp_min(1e-8)
                relative_peak = diff.abs().max() / reference.abs().max().clamp_min(1e-8)
                assert torch.isfinite(value).all() and relative_l2 < 0.03 and relative_peak < 0.05, name
                print(f"{name}: relative L2 {relative_l2:.6g}, relative peak error {relative_peak:.6g}")
        else:
            for name, value in results.items():
                torch.testing.assert_close(value, saved[name], atol=0, rtol=0, msg=name)
    print("CUDA passed: 256-slot output, hidden and all four projection gradients, saved vs recomputed Q")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=Path("assets/model"))
    parser.add_argument("--cuda-mixer", action="store_true", help="Test only the 256-slot CUDA mixer")
    args = parser.parse_args()
    torch.manual_seed(53)
    torch.set_num_threads(2)
    if args.cuda_mixer:
        verify_cuda_mixer()
    else:
        verify_model(args.model_dir)
