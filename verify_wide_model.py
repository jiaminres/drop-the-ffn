"""Verify the 256-slot RoPE model on CPU, or compare its fused attention operators on CUDA."""

import argparse
from pathlib import Path
from statistics import median

import torch
from transformers import GPTNeoConfig
from transformers.models.gpt_neo.modeling_gpt_neo import GPTNeoSelfAttention

from channel_mixer import ChannelMixer
from rotary_row_attention import RotaryRowAttention, rotary_angles
from train_experiment import build_model


@torch.no_grad()
def check_row_masks(model):
    # Isolate each real row-attention module: position 257 must see token 0 in all 16 heads.
    length = 258
    positions = torch.arange(length)[None, :]
    hidden = torch.randn(1, length, 512)
    angles = rotary_angles(positions, 32)
    for block in model.transformer.h:
        _, weights = block.attn(hidden, angles, None, None, output_attentions=True)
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
    custom_mask = torch.zeros(1, 1, 6, 6).masked_fill(future, -torch.inf)
    custom_mask[:, :, 2:, 1] = -torch.inf
    custom = model(ids, attention_mask=custom_mask, use_cache=False, output_attentions=True)
    assert custom.attentions[0][:, :, 2:, 1].count_nonzero() == 0
    torch.testing.assert_close(model(ids, attention_mask=custom_mask, use_cache=False).logits, custom.logits)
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


def row_step(row, hidden, angles, upstream, mask):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        output, _ = row(hidden, angles, mask, None, output_attentions=False)
    grads = torch.autograd.grad(output, (hidden, *row.parameters()), upstream)
    return output.detach(), grads


def check_cuda_row_gradients(row):
    hidden = torch.randn(2, 79, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    angles = rotary_angles(torch.arange(79, device="cuda")[None, :], 32)
    upstream = torch.randn_like(hidden)
    # Legacy training used the transformer's additive causal mask as well as GPT-Neo's internal bias.
    mask = (~torch.ones(79, 79, device="cuda", dtype=torch.bool).tril()).to(hidden.dtype)
    mask = mask.mul_(torch.finfo(hidden.dtype).min)[None, None]
    names = ("output", "hidden", *dict(row.named_parameters()))
    for backend in ("eager", "online"):
        row.backend = backend
        saved_shapes = []

        def pack(tensor):
            saved_shapes.append(tuple(tensor.shape))
            return tensor.detach()

        with torch.autograd.graph.saved_tensors_hooks(pack, lambda x: x):
            output, grads = row_step(row, hidden, angles, upstream, mask if backend == "eager" else None)
        saved_scores = any(shape[-2:] == (79, 79) and torch.Size(shape).numel() >= 2 * 16 * 79**2
                           for shape in saved_shapes)
        assert saved_scores == (backend == "eager"), (backend, saved_shapes)
        results = [value.float() for value in (output, *grads)]
        if backend == "eager":
            reference = results
        else:
            for name, value, expected in zip(names, results, reference):
                error = (value - expected).norm() / expected.norm().clamp_min(1e-8)
                assert error < 0.03, (name, error.item())
                print(f"{name}: relative L2 error {error.item():.6g}")

    # Check the executed backward node even on installations with several SDPA backends installed.
    with torch.autocast("cuda", dtype=torch.bfloat16):
        output, _ = row(hidden, angles, None, None, output_attentions=False)
    pending = [output.grad_fn]
    seen = set()
    while pending:
        node = pending.pop()
        if node is not None and node not in seen:
            seen.add(node)
            pending.extend(child for child, _ in node.next_functions)
    kernels = [node.name() for node in seen if "attention" in node.name().lower()]
    assert any(any(tag in name.lower() for tag in ("flash", "efficient", "cudnn")) for name in kernels), kernels
    print("Fused row autograd node:", ", ".join(kernels))


def benchmark_cuda_row(row):
    # Keep batch 32 to reproduce the original row benchmark, including projections and RoPE.
    batch, length, width = 32, 512, 512
    hidden = torch.randn(batch, length, width, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    upstream = torch.randn_like(hidden)
    angles = rotary_angles(torch.arange(length, device="cuda")[None, :], 32)
    mask = torch.zeros(length, length, device="cuda", dtype=hidden.dtype)
    mask.masked_fill_(torch.ones_like(mask, dtype=torch.bool).triu(1), torch.finfo(mask.dtype).min)
    peaks = {}
    print(f"Single BF16 training row, batch {batch}, heads 16, length {length}, head width 32")
    for backend in ("eager", "online"):
        row.backend = backend
        row_mask = mask[None, None] if backend == "eager" else None
        row_step(row, hidden, angles, upstream, row_mask)
        torch.cuda.synchronize()
        forward_times, backward_times = [], []
        forward_peaks, overall_peaks = [], []
        for _ in range(5):
            start, middle, end = (torch.cuda.Event(enable_timing=True) for _ in range(3))
            base = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            start.record()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                output, weights = row(hidden, angles, row_mask, None, output_attentions=False)
            del weights
            middle.record()
            forward_peak = torch.cuda.max_memory_allocated() - base
            grads = torch.autograd.grad(output, (hidden, *row.parameters()), upstream)
            end.record()
            end.synchronize()
            forward_times.append(start.elapsed_time(middle))
            backward_times.append(middle.elapsed_time(end))
            forward_peaks.append(forward_peak)
            overall_peaks.append(torch.cuda.max_memory_allocated() - base)
            del grads, output
        peaks[backend] = max(overall_peaks)
        print(f"{backend}: median forward {median(forward_times):.3f} ms, backward {median(backward_times):.3f} ms,"
              f" incremental forward peak {max(forward_peaks)/2**20:.1f} MiB,"
              f" incremental training peak {peaks[backend]/2**20:.1f} MiB")
    assert peaks["online"] < peaks["eager"], peaks


def verify_cuda_row(model_dir):
    config = GPTNeoConfig.from_pretrained(model_dir, local_files_only=True)
    row = RotaryRowAttention(GPTNeoSelfAttention(config, "global", layer_id=0)).to("cuda", torch.bfloat16)
    check_cuda_row_gradients(row)
    benchmark_cuda_row(row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=Path("assets/model"))
    cuda = parser.add_mutually_exclusive_group()
    cuda.add_argument("--cuda-mixer", action="store_true", help="Test only the 256-slot CUDA mixer")
    cuda.add_argument("--cuda-row", action="store_true", help="Check and benchmark one CUDA training row")
    args = parser.parse_args()
    torch.manual_seed(53)
    torch.set_num_threads(2)
    if args.cuda_mixer:
        verify_cuda_mixer()
    elif args.cuda_row:
        verify_cuda_row(args.model_dir)
    else:
        verify_model(args.model_dir)
