#!/usr/bin/env python3
"""Fit and freeze the offline RI-TBRM prompt-value baseline.

Input JSONL rows describe *independent reference-policy* rollouts, one row per
rollout.  Required fields:
  prompt_token_ids: list[int]
  reward: float
  beta: float (> 0)
Optional provenance fields are preserved in the checkpoint:
  prompt_id, split ("train"/"valid"), rollout_id, reference_model,
  reference_revision, sampling_temperature, response_token_ids.

Two initialization modes are supported:

* ``--init-mode ridge`` (default): fit :class:`sao.tbrm.PromptValueModel` on
  hashed prompt features with the target ``reward / beta``.
* ``--init-mode mean_reward``: build a frozen per-prompt lookup table whose
  value is ``mean(reward / beta)`` over the reference rollouts for that exact
  prompt token sequence.  ``--k 8`` uses exactly the first eight samples per
  prompt; ``--k 0`` uses all available rows.  The table is written as a JSONL
  value dataset (``--table-output``, default ``<output>.table.jsonl``) and can
  optionally be duplicated with ``--backup-table-output``.  Unseen prompts use
  a frozen weighted-global-mean fallback.

No current-actor data is accepted or inferred by this script.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import torch

from sao.tbrm import (
    PromptMeanValue,
    PromptMeanValueConfig,
    PromptValueConfig,
    PromptValueModel,
    value_metrics,
    write_json,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _prompt_tokens(row: dict[str, Any]) -> list[int]:
    if "prompt_token_ids" in row:
        tokens = row["prompt_token_ids"]
    elif "input_ids" in row:
        tokens = row["input_ids"]
        mask = row.get("prompt_mask")
        if mask is None:
            loss_mask = row.get("loss_mask")
            if loss_mask is None:
                raise ValueError("input_ids requires prompt_mask or loss_mask")
            mask = [not bool(value) for value in loss_mask]
        tokens = [token for token, keep in zip(tokens, mask) if bool(keep)]
    else:
        raise ValueError("row needs prompt_token_ids or input_ids")
    if not isinstance(tokens, list) or not tokens:
        raise ValueError("prompt_token_ids must be a non-empty list")
    if not all(isinstance(token, int) and token >= 0 for token in tokens):
        raise ValueError("prompt token ids must be non-negative integers")
    return tokens


def load_rollouts(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open() as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                row["_prompt_tokens"] = _prompt_tokens(row)
                reward = float(row["reward"])
                beta = float(row["beta"])
                if beta <= 0:
                    raise ValueError("beta must be positive")
                if not torch.isfinite(torch.tensor(reward)) or not torch.isfinite(torch.tensor(beta)):
                    raise ValueError("reward and beta must be finite")
                row["reward"] = reward
                row["beta"] = beta
                rows.append(row)
            except Exception as exc:
                raise ValueError(f"{path}:{line_number}: {exc}") from exc
    if not rows:
        raise ValueError(f"no rollout rows found in {path}")
    return rows


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as handle:
        for record in records:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _build_mean_table(
    rows: list[dict[str, Any]], table_split: str, k: int = 0
) -> tuple[
    list[tuple[int, ...]],
    list[float],
    list[int],
    float,
    list[dict[str, Any]],
]:
    """Group reference rollouts by exact prompt tokens and average reward/beta.

    ``k > 0`` uses exactly the first ``k`` samples (ordered by ``sample_index``
    when present) for every prompt and fails if a prompt has fewer samples.
    ``k == 0`` uses every available row.
    """

    if table_split not in ("train", "all"):
        raise ValueError("table_split must be 'train' or 'all'")
    if k < 0:
        raise ValueError("k must be non-negative")
    groups: dict[tuple[int, ...], list[dict[str, Any]]] = {}
    for row in rows:
        if table_split == "train" and row.get("split", "train") != "train":
            continue
        key = tuple(row["_prompt_tokens"])
        groups.setdefault(key, []).append(row)

    if not groups:
        raise ValueError(f"no {table_split} rows available for the value table")

    keys: list[tuple[int, ...]] = []
    values: list[float] = []
    counts: list[int] = []
    records: list[dict[str, Any]] = []
    for key in sorted(groups):
        group = groups[key]
        if k > 0:
            if all("sample_index" in row for row in group):
                group = sorted(group, key=lambda row: int(row["sample_index"]))
            group = group[:k]
            if len(group) != k:
                prompt_id = group[0].get("prompt_id", key[:4]) if group else key[:4]
                raise ValueError(
                    f"prompt {prompt_id!r} has only {len(group)} samples, need k={k}"
                )

        betas = {float(row["beta"]) for row in group}
        if len(betas) != 1:
            raise ValueError("all rollouts for one prompt must use the same beta")
        beta = betas.pop()
        splits = {str(row.get("split", "train")) for row in group}
        if len(splits) != 1:
            raise ValueError("one prompt cannot mix train and valid rollouts")
        split = splits.pop()

        rewards_over_beta = [float(row["reward"]) / beta for row in group]
        value = sum(rewards_over_beta) / len(rewards_over_beta)
        keys.append(key)
        values.append(value)
        counts.append(len(group))
        records.append(
            {
                "prompt_id": str(group[0].get("prompt_id", "")),
                "split": split,
                "n": len(group),
                "k_requested": k,
                "beta": beta,
                "value": value,
                "target": "mean(reward / beta) over reference rollouts",
                "prompt_token_ids": list(key),
            }
        )

    total = sum(counts)
    fallback = sum(value * count for value, count in zip(values, counts)) / total
    return keys, values, counts, fallback, records


def _run_mean_mode(args: argparse.Namespace, rows: list[dict[str, Any]]) -> None:
    """Initialize v(x) from per-prompt mean reference reward/beta."""

    betas = sorted({float(row["beta"]) for row in rows})
    if len(betas) != 1:
        raise ValueError("mean_reward initialization requires exactly one beta")
    beta = betas[0]

    keys, values, counts, fallback, records = _build_mean_table(
        rows, args.table_split, k=args.k
    )
    model = PromptMeanValue(
        PromptMeanValueConfig(fallback="global_mean"),
        keys=keys,
        values=values,
        counts=counts,
        fallback=fallback,
    )

    table_path = args.table_output or args.output.with_suffix(".table.jsonl")
    _write_jsonl(table_path, records)
    backup_path = args.backup_table_output
    if backup_path is not None:
        _write_jsonl(backup_path, records)

    train_rows = [row for row in rows if row.get("split", "train") == "train"]
    valid_rows = [row for row in rows if row.get("split") == "valid"]
    if not train_rows:
        raise ValueError("mean_reward initialization requires at least one train row")
    train_pred = model.predict_prompts([row["_prompt_tokens"] for row in train_rows])
    train_target = torch.tensor([row["reward"] / row["beta"] for row in train_rows])
    train_metrics = value_metrics(train_pred, train_target)
    valid_metrics = None
    if valid_rows:
        valid_pred = model.predict_prompts([row["_prompt_tokens"] for row in valid_rows])
        valid_target = torch.tensor([row["reward"] / row["beta"] for row in valid_rows])
        valid_metrics = value_metrics(valid_pred, valid_target)

    metadata = {
        "source_rollouts": str(args.rollouts.resolve()),
        "source_sha256": _sha256(args.rollouts),
        "init_mode": "mean_reward",
        "table_split": args.table_split,
        "k": args.k,
        "n_rollouts": len(rows),
        "n_prompts": len(keys),
        "n_train": len(train_rows),
        "n_valid": len(valid_rows),
        "beta": beta,
        "target": "mean(reward / beta) over reference rollouts",
        "fallback": "global_mean",
        "fallback_value": fallback,
        "min_samples_per_prompt": min(counts),
        "max_samples_per_prompt": max(counts),
        "frozen": True,
        "trainer_optimizer_includes_value": False,
        "value_table": str(table_path.resolve()),
        "backup_value_table": (
            str(backup_path.resolve()) if backup_path is not None else None
        ),
    }
    model.save_checkpoint(args.output, metadata)
    loaded, loaded_metadata = PromptMeanValue.from_checkpoint(args.output)
    loaded.assert_frozen()
    if loaded_metadata != metadata:
        raise RuntimeError("checkpoint metadata round-trip mismatch")

    result = {
        "checkpoint": str(args.output.resolve()),
        "checkpoint_sha256": loaded.checkpoint_sha256(args.output),
        "init_mode": "mean_reward",
        "k": args.k,
        "value_table": str(table_path.resolve()),
        "backup_value_table": (
            str(backup_path.resolve()) if backup_path is not None else None
        ),
        "train": train_metrics,
        "valid": valid_metrics,
        "metadata": metadata,
    }
    metrics_path = args.metrics or args.output.with_suffix(".metrics.json")
    write_json(metrics_path, result)
    print(json.dumps(result, indent=2, sort_keys=True))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rollouts", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--metrics", type=Path)
    parser.add_argument(
        "--init-mode",
        choices=["ridge", "mean_reward"],
        default="ridge",
        help=(
            "ridge: fit a hashed-feature regressor; "
            "mean_reward: per-prompt mean(reward / beta) lookup table"
        ),
    )
    parser.add_argument(
        "--table-split",
        choices=["train", "all"],
        default="train",
        help="Rollout split used to build the mean_reward table",
    )
    parser.add_argument(
        "--table-output",
        type=Path,
        help="JSONL prompt-value dataset (default: <output>.table.jsonl)",
    )
    parser.add_argument(
        "--backup-table-output",
        type=Path,
        help="Optional backup copy of the per-prompt value dataset",
    )
    parser.add_argument(
        "--k",
        "--samples-per-prompt",
        dest="k",
        type=int,
        default=0,
        help=(
            "Use exactly the first K reference rollouts per prompt for "
            "mean_reward (0 uses all available rows)"
        ),
    )
    parser.add_argument("--dim", type=int, default=512)
    parser.add_argument("--hash-seed", type=int, default=17)
    parser.add_argument("--ridge", type=float, default=1.0)
    parser.add_argument("--no-normalize", action="store_true")
    args = parser.parse_args()

    rows = load_rollouts(args.rollouts)
    if args.init_mode == "mean_reward":
        _run_mean_mode(args, rows)
        return

    train_rows = [row for row in rows if row.get("split", "train") == "train"]
    valid_rows = [row for row in rows if row.get("split") == "valid"]
    if not train_rows:
        raise ValueError("at least one split=train row is required")

    model = PromptValueModel(
        PromptValueConfig(
            dim=args.dim,
            hash_seed=args.hash_seed,
            normalize=not args.no_normalize,
        )
    )
    train_targets = torch.tensor([row["reward"] / row["beta"] for row in train_rows])
    train_metrics = model.fit(
        [row["_prompt_tokens"] for row in train_rows],
        train_targets,
        ridge=args.ridge,
    )
    valid_metrics = None
    if valid_rows:
        pred = model.predict_prompts([row["_prompt_tokens"] for row in valid_rows])
        target = torch.tensor([row["reward"] / row["beta"] for row in valid_rows])
        valid_metrics = value_metrics(pred, target)

    betas = sorted({row["beta"] for row in rows})
    references = sorted({str(row.get("reference_model", "unspecified")) for row in rows})
    metadata = {
        "source_rollouts": str(args.rollouts.resolve()),
        "source_sha256": _sha256(args.rollouts),
        "n_rollouts": len(rows),
        "n_train": len(train_rows),
        "n_valid": len(valid_rows),
        "beta": betas[0] if len(betas) == 1 else betas,
        "target": "reward / beta",
        "reference_models": references,
        "ridge": args.ridge,
        "frozen": True,
        "trainer_optimizer_includes_value": False,
    }
    model.save_checkpoint(args.output, metadata)
    loaded, loaded_metadata = PromptValueModel.from_checkpoint(args.output)
    loaded.assert_frozen()
    if loaded_metadata != metadata:
        raise RuntimeError("checkpoint metadata round-trip mismatch")

    result = {
        "checkpoint": str(args.output.resolve()),
        "checkpoint_sha256": loaded.checkpoint_sha256(args.output),
        "train": train_metrics,
        "valid": valid_metrics,
        "metadata": metadata,
    }
    metrics_path = args.metrics or args.output.with_suffix(".metrics.json")
    write_json(metrics_path, result)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
