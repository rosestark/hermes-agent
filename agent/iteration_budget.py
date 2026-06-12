"""Per-agent iteration budget — thread-safe consume/refund counter.

Extracted from ``run_agent.py``.  Each ``AIAgent`` instance (parent or
subagent) holds an :class:`IterationBudget`; the parent's cap comes from
``max_iterations`` (default 90), each subagent's cap comes from
``delegation.max_iterations`` (default 50).

``run_agent`` re-exports ``IterationBudget`` so existing
``from run_agent import IterationBudget`` imports keep working unchanged.
"""

from __future__ import annotations

import math
import re
import threading
from typing import Any


_INTEGER_STRING_RE = re.compile(r"^[+-]?\d+$")


def resolve_iteration_limit(raw: Any, default: int = 90) -> int:
    """Return a safe iteration cap without truncating accidental values.

    ``0`` and negative integral values are deliberate unlimited sentinels.
    YAML booleans are ``int`` subclasses and floats truncate under ``int()``;
    accepting either blindly can turn ``false``/``0.5`` into accidental
    unlimited runs.  Accept only integral ints, integral finite floats, and
    integer-shaped strings.
    """
    fallback = int(default)
    if raw is None or isinstance(raw, bool):
        return fallback
    if isinstance(raw, int):
        return raw
    if isinstance(raw, float):
        if math.isfinite(raw) and raw.is_integer():
            return int(raw)
        return fallback
    if isinstance(raw, str):
        value = raw.strip()
        if _INTEGER_STRING_RE.fullmatch(value):
            return int(value)
    return fallback


class IterationBudget:
    """Thread-safe iteration counter for an agent.

    Each agent (parent or subagent) gets its own ``IterationBudget``.
    The parent's budget is capped at ``max_iterations`` (default 90), unless
    the cap is set to ``0`` or a negative value, which means unlimited.
    Each subagent gets an independent budget capped at
    ``delegation.max_iterations`` (default 50) — this means total
    iterations across parent + subagents can exceed the parent's cap.
    Users control the per-subagent limit via ``delegation.max_iterations``
    in config.yaml.

    ``execute_code`` (programmatic tool calling) iterations are refunded via
    :meth:`refund` so they don't eat into the budget.
    """

    def __init__(self, max_total: int):
        self.max_total = resolve_iteration_limit(max_total, default=90)
        self._used = 0
        self._lock = threading.Lock()

    @property
    def unlimited(self) -> bool:
        """Whether this budget has no hard iteration cap.

        ``agent.max_turns: 0`` is the explicit unlimited sentinel.  Negative
        values are treated the same way to avoid surprising immediate exits
        if a config file carries ``-1`` as a conventional "no limit" value.
        """
        return self.max_total <= 0

    def consume(self) -> bool:
        """Try to consume one iteration.  Returns True if allowed."""
        with self._lock:
            if not self.unlimited and self._used >= self.max_total:
                return False
            self._used += 1
            return True

    def refund(self) -> None:
        """Give back one iteration (e.g. for execute_code turns)."""
        with self._lock:
            if self._used > 0:
                self._used -= 1

    @property
    def used(self) -> int:
        with self._lock:
            return self._used

    @property
    def remaining(self) -> int:
        with self._lock:
            if self.unlimited:
                # Keep the public type integer-like for callers/loggers/tests,
                # while making exhaustion checks (remaining <= 0) stay false.
                return 2**63 - 1
            return max(0, self.max_total - self._used)


__all__ = ["IterationBudget", "resolve_iteration_limit"]
