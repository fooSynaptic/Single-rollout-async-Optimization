"""Deterministic reward helpers for public math smoke datasets."""

from __future__ import annotations

import re
from typing import Any

_NUMBER = re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|[-+]?\.\d+")


def _last_number(text: str) -> str | None:
    matches = _NUMBER.findall(text.replace("−", "-"))
    return matches[-1].replace(",", "") if matches else None


def gsm8k_reward(response: str, ground_truth: Any) -> float:
    """Exact deterministic reward for GSM8K's final ``####`` answer.

    The ground truth is the public GSM8K answer string.  A response is correct
    when its final numeric answer equals the ground truth. If the response
    uses the GSM8K marker, score only the text following that marker.
    """

    truth = str(ground_truth)
    if "####" in truth:
        truth = truth.rsplit("####", 1)[-1]
    expected = _last_number(truth)
    if expected is None:
        return 0.0
    predicted = _last_number(response.rsplit("####", 1)[-1])
    if predicted is None:
        return 0.0
    try:
        return float(abs(float(predicted) - float(expected)) <= 1e-9)
    except ValueError:
        return 0.0


__all__ = ["gsm8k_reward"]
