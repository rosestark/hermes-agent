"""Tests for IterationBudget thread safety.

The `used` property must acquire the lock before reading `_used` to prevent
data races with concurrent `consume()` / `refund()` calls.
"""
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest


def test_iteration_budget_used_is_thread_safe():
    """Iterating `used` while other threads consume/refund must not crash.

    Before the fix, `used` returned `_used` directly without holding the lock,
    so a concurrent `consume()` could observe a partially-updated value or
    cause the C-level `list.append` to raise a ValueError ("list size changed").
    """
    from run_agent import IterationBudget

    budget = IterationBudget(max_total=1000)
    num_threads = 10
    operations_per_thread = 200

    errors = []

    def worker(consume: bool):
        try:
            for _ in range(operations_per_thread):
                if consume:
                    budget.consume()
                else:
                    budget.refund()
                # Also read `used` to exercise the property
                _ = budget.used
        except Exception as exc:
            errors.append(exc)

    with ThreadPoolExecutor(max_workers=num_threads * 2) as executor:
        # Half the threads consume, half refund
        futures = []
        for i in range(num_threads):
            consume = i < num_threads // 2
            futures.append(executor.submit(worker, consume))
            futures.append(executor.submit(worker, consume))

        for f in futures:
            f.result()

    assert not errors, f"Thread safety violation: {errors}"
    # Final value should be within expected bounds
    assert 0 <= budget.used <= budget.max_total


def test_iteration_budget_consume_returns_false_when_exhausted():
    """consume() must return False once the budget is exhausted."""
    from run_agent import IterationBudget

    budget = IterationBudget(max_total=3)
    assert budget.consume() is True
    assert budget.consume() is True
    assert budget.consume() is True
    assert budget.consume() is False


def test_iteration_budget_refund_restores_consume():
    """refund() after consume() must allow one more consume()."""
    from run_agent import IterationBudget

    budget = IterationBudget(max_total=2)
    assert budget.consume() is True
    assert budget.consume() is True
    assert budget.consume() is False  # exhausted
    budget.refund()
    assert budget.consume() is True


def test_iteration_budget_used_reflects_consume_and_refund():
    """used property must accurately reflect consume() and refund() calls."""
    from run_agent import IterationBudget

    budget = IterationBudget(max_total=10)

    assert budget.used == 0
    budget.consume()
    assert budget.used == 1
    budget.consume()
    assert budget.used == 2
    budget.refund()
    assert budget.used == 1
    budget.refund()
    assert budget.used == 0


def test_iteration_budget_remaining():
    """remaining property must equal max_total - used."""
    from run_agent import IterationBudget

    budget = IterationBudget(max_total=5)

    assert budget.remaining == 5
    budget.consume()
    assert budget.remaining == 4
    budget.consume()
    budget.consume()
    assert budget.remaining == 2
    budget.refund()
    assert budget.remaining == 3


def test_iteration_budget_zero_is_unlimited():
    """max_total=0 is the explicit unlimited sentinel."""
    from run_agent import IterationBudget

    budget = IterationBudget(max_total=0)

    assert budget.unlimited is True
    for _ in range(100):
        assert budget.consume() is True
    assert budget.used == 100
    assert budget.remaining > 0


def test_iteration_budget_negative_is_unlimited():
    """Negative caps are treated as unlimited instead of immediate exhaustion."""
    from run_agent import IterationBudget

    budget = IterationBudget(max_total=-1)

    assert budget.unlimited is True
    assert budget.consume() is True
    assert budget.used == 1


@pytest.mark.parametrize(
    ("raw", "expected"),
    [(0, 0), ("0", 0), (-1, -1), ("-1", -1), (90, 90), ("90", 90)],
)
def test_resolve_iteration_limit_accepts_integral_values(raw, expected):
    """Explicit integral caps keep 0/negative unlimited sentinels intact."""
    from agent.iteration_budget import resolve_iteration_limit

    assert resolve_iteration_limit(raw, default=123) == expected


@pytest.mark.parametrize("raw", [False, True, 0.5, "0.5", float("inf"), "inf", None])
def test_resolve_iteration_limit_rejects_bool_and_non_integral_values(raw):
    """Booleans/floats must not truncate into accidental unlimited caps."""
    from agent.iteration_budget import resolve_iteration_limit

    assert resolve_iteration_limit(raw, default=123) == 123


@pytest.mark.parametrize("raw", [False, True, 0.5, "0.5", float("inf")])
def test_iteration_budget_invalid_caps_fall_back_to_default(raw):
    """Direct IterationBudget callers must not get accidental unlimited caps."""
    from run_agent import IterationBudget

    budget = IterationBudget(max_total=raw)

    assert budget.max_total == 90
    assert budget.unlimited is False
