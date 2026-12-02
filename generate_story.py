"""Generate greedy TinyStories continuations from a local dynamic checkpoint or official model."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
import transformers
from tokenizers import Tokenizer

from train_experiment import build_model, durable_json


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", type=Path, help="Dynamic pilot or full-epoch checkpoint")
    source.add_argument("--official", action="store_true", help="Use official weights in --model-dir")
    parser.add_argument("--expected-epoch", type=int, help="Require this many completed full epochs and no partial epoch")
    parser.add_argument("--model-dir", type=Path, default=Path("assets/model"))
    parser.add_argument("--prompt", action="append", required=True, help="Repeat for multiple stories")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--threads", type=int, default=4, help="CPU intra-op threads")
    args = parser.parse_args()
    if args.threads < 1 or args.max_new_tokens < 1:
        parser.error("--threads and --max-new-tokens must be positive")
    if args.expected_epoch is not None and (args.official or args.expected_epoch < 0):
        parser.error("--expected-epoch requires a checkpoint and a nonnegative epoch")
    args.variant = "pretrained" if args.official else "dynamic"
    return args


def load_model(args):
    config_hash = hashlib.sha256((args.model_dir / "config.json").read_bytes()).hexdigest()
    info = {"variant": args.variant, "config_sha256": config_hash}
    if args.checkpoint:
        snapshot = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
        signature = snapshot["signature"]
        if signature["variant"] not in ("dynamic", "dynamic_global54") or signature["config_sha256"] != config_hash:
            raise ValueError("Checkpoint is incompatible with the dynamic model configuration")
        args.variant = info["variant"] = signature["variant"]
        model = build_model(args)
        progress = snapshot["progress"]
        epoch = progress.get("epochs_completed")
        next_block = progress.get("next_block")
        if args.expected_epoch is not None and (epoch != args.expected_epoch or next_block != 0):
            raise ValueError(f"Expected epoch {args.expected_epoch} at its boundary, "
                             f"found epochs_completed={epoch}, next_block={next_block}")
        model.load_state_dict(snapshot["model"], strict=True)
        pilot_tokens = progress["tokens"] if epoch is None else progress["pilot_tokens"]
        full_tokens = 0 if epoch is None else progress["tokens"]
        info.update(checkpoint=args.checkpoint.name, step=progress["step"], epochs_completed=epoch,
                    next_block=next_block, pilot_tokens=pilot_tokens, full_corpus_tokens=full_tokens,
                    cumulative_train_tokens=pilot_tokens + full_tokens)
    else:
        model = build_model(args)
    return model.to(args.device).eval(), info


@torch.inference_mode()
def generate(model, tokenizer, prompt, args):
    ids = tokenizer.encode(prompt, add_special_tokens=False).ids
    if not ids:
        raise ValueError("Each prompt must contain at least one token")
    if len(ids) + args.max_new_tokens > model.config.max_position_embeddings:
        raise ValueError("Prompt and generation budget exceed the model's position limit")
    inputs = torch.tensor([ids], dtype=torch.long, device=args.device)
    eos = model.config.eos_token_id
    outputs = model.generate(input_ids=inputs, attention_mask=torch.ones_like(inputs),
                             do_sample=False, num_beams=1, use_cache=True,
                             eos_token_id=eos, pad_token_id=eos, max_new_tokens=args.max_new_tokens)
    generated = outputs[0, len(ids):].tolist()
    ended = bool(generated) and generated[-1] == eos
    visible = generated[:-1] if ended else generated
    continuation = tokenizer.decode(visible, skip_special_tokens=False)
    return {
        "prompt": prompt, "prompt_tokens": len(ids), "generated_tokens": len(generated),
        "continuation_tokens": len(visible), "stop_reason": "eos" if ended else "length",
        "generated_token_ids": generated, "raw_continuation": tokenizer.decode(generated, skip_special_tokens=False),
        "continuation": continuation, "full_text": prompt + continuation,
    }


def main():
    args = parse_args()
    torch.set_num_threads(args.threads)
    model, info = load_model(args)
    tokenizer_path = args.model_dir / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    if tokenizer.token_to_id("<|endoftext|>") != model.config.eos_token_id:
        raise ValueError("Model and tokenizer disagree on the end-of-text token")
    stories = [generate(model, tokenizer, prompt, args) for prompt in args.prompt]
    settings = dict(decoding="greedy", do_sample=False, num_beams=1, use_cache=True,
                    max_new_tokens=args.max_new_tokens, eos_token_id=model.config.eos_token_id,
                    pad_token_id=model.config.eos_token_id, device=args.device, threads=args.threads,
                    dtype=str(model.dtype), torch_version=str(torch.__version__),
                    transformers_version=transformers.__version__,
                    tokenizer_sha256=hashlib.sha256(tokenizer_path.read_bytes()).hexdigest())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    durable_json(args.out, dict(model=info, settings=settings, stories=stories))
    print(json.dumps(dict(output=str(args.out), stories=len(stories), model=info)), flush=True)


if __name__ == "__main__":
    main()
