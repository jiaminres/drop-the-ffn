"""Compare eager and fused BF16 channel mixing on CUDA. Run on an idle GPU for timing."""

import argparse
import gc
import json
import statistics
from pathlib import Path

import torch

from channel_mixer import ChannelMixer


def compare_tensor(eager, fused):
    a, b = eager.detach().float(), fused.detach().float()
    error = (a - b).norm() / a.norm().clamp_min(1e-8)
    peak = (a - b).abs().max() / a.abs().max().clamp_min(1e-8)
    if not torch.isfinite(b).all() or error > 0.03 or peak > 0.05:
        raise AssertionError(f"BF16 comparison failed: relative L2 {error.item()}, max/scale {peak.item()}")
    return {"relative_l2": error.item(), "max_error_over_peak": peak.item()}


def verify():
    from channel_attention_triton import channel_attention

    torch.manual_seed(91)
    checks = {}
    for scale in (0., 1., 3.):
        q, k = [(torch.randn(9, 64, 32, device="cuda") * scale).bfloat16().requires_grad_()
                for _ in range(2)]
        v = torch.randn(9, 64, device="cuda", requires_grad=True)
        dy = torch.randn_like(v, dtype=torch.bfloat16)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            weights = (torch.bmm(q, k.transpose(1, 2)) * (32**-0.5)).softmax(-1)
            reference = torch.bmm(weights, v.unsqueeze(-1).to(weights.dtype)).squeeze(-1)
            actual = channel_attention(q, k, v)
        eager_grads = torch.autograd.grad(reference, (q, k, v), dy)
        fused_grads = torch.autograd.grad(actual, (q, k, v), dy)
        checks[f"score_scale_{scale}"] = {
            name: compare_tensor(a, b) for name, a, b in
            zip(("output", "dQ", "dK", "dV"), (reference, *eager_grads), (actual, *fused_grads))}

    first, second = ChannelMixer("eager").cuda(), ChannelMixer("triton").cuda()
    second.load_state_dict(first.state_dict(), strict=True)
    x = torch.randn(2, 5, 512, device="cuda", requires_grad=True)
    dy = torch.randn_like(x, dtype=torch.bfloat16)
    results = []
    for mixer in (first, second):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y = mixer(x)
        results.append((y, *torch.autograd.grad(y, (x, mixer.q_proj.weight, mixer.k_proj.weight), dy)))
    checks["whole_module"] = {
        name: compare_tensor(a, b) for name, a, b in
        zip(("output", "dX", "dWq", "dWk"), *results)}
    return checks


def bench(backend, batch, length, repeats):
    torch.manual_seed(42)
    m = ChannelMixer(backend).cuda()
    x = torch.randn(batch, length, 512, device="cuda", requires_grad=True)
    dy = torch.randn_like(x, dtype=torch.bfloat16)
    peaks, times = [], []
    for i in range(repeats + 2):
        m.zero_grad(set_to_none=True)
        x.grad = None
        torch.cuda.synchronize()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        start, middle, end = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
        start.record()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y = m(x)
        middle.record()
        fwd = torch.cuda.max_memory_allocated() - base
        live = torch.cuda.memory_allocated() - base
        torch.cuda.reset_peak_memory_stats()
        y.backward(dy)
        end.record()
        end.synchronize()
        bwd = torch.cuda.max_memory_allocated() - base
        if i >= 2:
            peaks.append((fwd, live, bwd))
            times.append((start.elapsed_time(middle), middle.elapsed_time(end)))
        del y
    return dict(backend=backend, batch=batch, length=length,
                forward_peak_mib=max(p[0] for p in peaks)/2**20,
                forward_end_live_mib=max(p[1] for p in peaks)/2**20,
                backward_peak_mib=max(p[2] for p in peaks)/2**20,
                forward_ms=statistics.median(t[0] for t in times),
                backward_ms=statistics.median(t[1] for t in times))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--length", type=int, default=512)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--backends", choices=("eager", "triton", "sdpa"), nargs="+",
                        default=["eager", "triton"])
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if min(args.batch, args.length, args.repeats) <= 0:
        parser.error("Batch size, sequence length and repeats must be positive")
    report = dict(torch=torch.__version__, gpu=torch.cuda.get_device_name(), validation=verify())
    if not args.verify_only:
        report["benchmark"] = []
        for backend in args.backends:
            gc.collect()
            torch.cuda.empty_cache()
            report["benchmark"].append(bench(backend, args.batch, args.length, args.repeats))
    result = json.dumps(report, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(result+"\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
