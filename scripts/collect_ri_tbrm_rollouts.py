#!/usr/bin/env python3
"""Collect independent fixed-reference rollouts for offline RI-TBRM value fitting.

This script never loads or updates a current actor.  It samples from the single
``--reference-model`` supplied on the command line and writes one JSONL row per
rollout.  The reward callable is imported from ``module:function`` and must
accept ``(response: str, ground_truth: Any) -> float``.

Example:
  python scripts/collect_ri_tbrm_rollouts.py \
    --reference-model /models/Qwen2.5-Math-1.5B \
    --dataset Hendrycks/MATH --split train --prompt-column problem \
    --answer-column answer --reward-fn my_rewards:math_reward \
    --output artifacts/ri_tbrm_value/reference_rollouts.jsonl --beta 0.002
"""

from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path
from typing import Any

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer


def _load_reward_fn(spec: str):
    module_name, separator, function_name = spec.partition(":")
    if not separator or not module_name or not function_name:
        raise ValueError("--reward-fn must use module:function syntax")
    function = getattr(importlib.import_module(module_name), function_name)
    if not callable(function):
        raise TypeError(f"{spec} is not callable")
    return function


def _prompt_text(row: dict[str, Any], args: argparse.Namespace, tokenizer) -> str:
    if args.messages_column and args.messages_column in row:
        messages = row[args.messages_column]
        if tokenizer.chat_template is None:
            raise ValueError("dataset has messages but tokenizer has no chat_template")
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    if args.prompt_column not in row:
        raise ValueError(f"dataset row has no {args.prompt_column!r} column")
    value = row[args.prompt_column]
    return str(value)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-model", required=True)
    parser.add_argument("--reference-revision", default="main")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--dataset-config", default=None)
    parser.add_argument("--split", default="train")
    parser.add_argument("--messages-column", default="messages")
    parser.add_argument("--prompt-column", default="prompt")
    parser.add_argument("--answer-column", default="answer")
    parser.add_argument("--prompt-suffix", default="", help="Text appended to every public task prompt")
    parser.add_argument("--reward-fn", required=True, help="module:function(response, ground_truth)")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--beta", required=True, type=float)
    parser.add_argument("--samples-per-prompt", type=int, default=1)
    parser.add_argument("--max-prompts", type=int, default=0, help="0 means all")
    parser.add_argument(
        "--valid-modulo",
        type=int,
        default=0,
        help="If >0, every Nth prompt is held out as split=valid (before replication).",
    )
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    args = parser.parse_args()
    if args.beta <= 0:
        raise ValueError("--beta must be positive")
    if args.samples_per_prompt < 1 or args.max_new_tokens < 1 or args.valid_modulo < 0:
        raise ValueError("samples-per-prompt, max-new-tokens, and valid-modulo are invalid")

    torch.manual_seed(args.seed)
    reward_fn = _load_reward_fn(args.reward_fn)
    tokenizer = AutoTokenizer.from_pretrained(args.reference_model, revision=args.reference_revision)
    dtype = getattr(torch, args.dtype)
    model = AutoModelForCausalLM.from_pretrained(
        args.reference_model,
        revision=args.reference_revision,
        torch_dtype=dtype,
    ).to(args.device)
    model.eval()
    model.requires_grad_(False)
    dataset = load_dataset(args.dataset, args.dataset_config, split=args.split)
    if args.max_prompts > 0:
        dataset = dataset.select(range(min(args.max_prompts, len(dataset))))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    count = 0
    try:
        with temporary.open("w") as handle:
            for prompt_index, row in enumerate(dataset):
                split = (
                    "valid"
                    if args.valid_modulo > 0 and prompt_index % args.valid_modulo == 0
                    else "train"
                )
                prompt_text = _prompt_text(row, args, tokenizer) + args.prompt_suffix
                encoded = tokenizer(prompt_text, return_tensors="pt", add_special_tokens=True).to(args.device)
                prompt_token_ids = encoded["input_ids"][0].cpu().tolist()
                ground_truth = row[args.answer_column]
                for sample_index in range(args.samples_per_prompt):
                    with torch.inference_mode():
                        generated = model.generate(
                            **encoded,
                            do_sample=args.temperature > 0,
                            temperature=args.temperature if args.temperature > 0 else None,
                            top_p=args.top_p,
                            max_new_tokens=args.max_new_tokens,
                            pad_token_id=tokenizer.eos_token_id,
                        )
                    response_ids = generated[0, encoded["input_ids"].shape[1] :].cpu().tolist()
                    response = tokenizer.decode(response_ids, skip_special_tokens=True)
                    reward = float(reward_fn(response, ground_truth))
                    if not torch.isfinite(torch.tensor(reward)):
                        raise ValueError(f"non-finite reward at prompt {prompt_index}")
                    payload = {
                        "prompt_id": str(row.get("id", prompt_index)),
                        "split": split,
                        "rollout_id": f"{args.seed}-{prompt_index}-{sample_index}",
                        "prompt_token_ids": prompt_token_ids,
                        "response_token_ids": response_ids,
                        "response": response,
                        "ground_truth": ground_truth,
                        "reward": reward,
                        "beta": args.beta,
                        "reference_model": args.reference_model,
                        "reference_revision": args.reference_revision,
                        "sampling_temperature": args.temperature,
                        "top_p": args.top_p,
                        "max_new_tokens": args.max_new_tokens,
                        "seed": args.seed,
                    }
                    # JSON cannot encode some dataset values (e.g. numpy arrays).
                    handle.write(json.dumps(payload, default=str) + "\n")
                    count += 1
        temporary.replace(args.output)
    finally:
        if temporary.exists():
            temporary.unlink()
    print(json.dumps({"output": str(args.output.resolve()), "rollouts": count}, indent=2))


if __name__ == "__main__":
    main()
