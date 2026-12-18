from __future__ import annotations

import concurrent.futures
import time

import pytest

pytest.importorskip("areal")

from areal.reward import (  # noqa: E402
    MathVerifyWorker,
    get_math_verify_worker,
    get_verify_timeout_count,
)


def _worker_verify_twice(_: int) -> tuple[float, float, float, float]:
    """Simulate a local reward ProcessPool worker hitting a stuck verifier."""
    worker = MathVerifyWorker(timeout=0.05)
    original = worker._verify_impl

    def stuck(response: str, ground_truth: str) -> float:
        time.sleep(5.0)
        return 1.0

    worker._verify_impl = stuck
    t0 = time.monotonic()
    first = worker.verify(r"\boxed{1}", "1")
    dt_first = time.monotonic() - t0

    # The hard timeout must interrupt in place, so the worker immediately
    # handles the next verification instead of queueing behind the stuck one.
    worker._verify_impl = original
    worker.timeout = 30.0
    t1 = time.monotonic()
    second = worker.verify(r"\boxed{2}", "2")
    dt_second = time.monotonic() - t1
    return first, dt_first, second, dt_second


def test_math_verify_hard_timeout_does_not_cascade_in_reward_worker() -> None:
    # This mirrors AsyncRewardWrapper's ProcessPoolExecutor: each worker's
    # verify runs on its own main thread.
    before = get_verify_timeout_count()
    with concurrent.futures.ProcessPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(_worker_verify_twice, range(2)))

    for first, dt_first, second, dt_second in results:
        assert first == 0.0
        assert dt_first < 1.0
        assert second == 1.0
        assert dt_second < 3.0
    assert get_verify_timeout_count() == before


def test_math_verify_default_timeout_and_env_override(monkeypatch) -> None:
    assert MathVerifyWorker().timeout == 30.0
    assert MathVerifyWorker(timeout=None).timeout is None

    import areal.reward as reward_module

    monkeypatch.setattr(reward_module, "_MATH_VERIFY_WORKER", None)
    monkeypatch.setenv("AREAL_MATH_VERIFY_TIMEOUT", "7.5")
    assert get_math_verify_worker().timeout == 7.5

    monkeypatch.setattr(reward_module, "_MATH_VERIFY_WORKER", None)
    monkeypatch.setenv("AREAL_MATH_VERIFY_TIMEOUT", "not-a-number")
    assert get_math_verify_worker().timeout == 30.0
