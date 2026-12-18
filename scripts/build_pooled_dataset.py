#!/usr/bin/env python3
"""Annotate a GSM8K-style dataset with RI-TBRM sampling pools.

Pool 1: prompts whose k reference rollouts are all correct OR all wrong.
Pool 2: every other prompt (mixed rewards).

The output keeps ``question``/``answer`` and adds ``pool`` (1 or 2),
``prompt_id`` and the fitted ``value``.  ``areal.utils.dataloader`` recognizes
the ``pool`` column and builds batches with the requested pool-1 fraction.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from datasets import DatasetDict, load_from_disk


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--value-table", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    rows = [
        json.loads(line)
        for line in args.value_table.read_text().splitlines()
        if line.strip()
    ]
    by_id = {int(row["prompt_id"]): row for row in rows}
    if len(by_id) != len(rows):
        raise ValueError("value table has duplicate prompt_id values")

    source = load_from_disk(str(args.data))
    if isinstance(source, DatasetDict):
        if "train" not in source:
            raise ValueError(f"{args.data} has no train split")
        dataset = source["train"]
    else:
        dataset = source

    expected = set(range(len(dataset)))
    if set(by_id) != expected:
        missing = sorted(expected - set(by_id))[:10]
        extra = sorted(set(by_id) - expected)[:10]
        raise ValueError(
            f"value table does not match dataset indices: missing={missing} extra={extra}"
        )

    def annotate(example, index: int):
        row = by_id[index]
        value = float(row["value"])
        # A value of exactly 0 / 500 with beta=0.002 means 0/8 or 8/8.
        pool = 1 if value in (0.0, 500.0) else 2
        return {
            "pool": pool,
            "prompt_id": str(row.get("prompt_id", index)),
            "value": value,
        }

    dataset = dataset.map(
        annotate,
        with_indices=True,
        desc="annotate RI-TBRM pools",
    )
    DatasetDict({"train": dataset}).save_to_disk(str(args.output))

    counts = {1: 0, 2: 0}
    for value in dataset["pool"]:
        counts[int(value)] += 1
    summary = {
        "source": str(args.data),
        "value_table": str(args.value_table),
        "output": str(args.output),
        "prompts": len(dataset),
        "pool1_all_correct_or_wrong": counts[1],
        "pool2_mixed": counts[2],
        "pool1_fraction": counts[1] / len(dataset),
        "pool2_fraction": counts[2] / len(dataset),
    }
    (args.output / "pool_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
