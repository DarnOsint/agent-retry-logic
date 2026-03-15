"""
Lightweight in-process telemetry for retry operations.

RetryMonitor collects per-function attempt records and exposes aggregate
statistics so you can answer questions like:
  "What is the success rate for my OpenAI calls?"
  "On average how many retries does my embedding function need?"

All state is held in-memory (no network / disk I/O).  For production use
you can subclass RetryMonitor and override ``record_attempt`` to also ship
metrics to Datadog, Prometheus, or any other backend.
"""

from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class _AttemptRecord:
    """Single attempt record stored by RetryMonitor."""

    fn_name: str
    attempt: int
    success: bool
    timestamp: float = field(default_factory=time.time)
    error: Optional[str] = None


class RetryMonitor:
    """
    Collects and reports retry telemetry for one or more functions.

    Usage
    -----
    >>> monitor = RetryMonitor()
    >>> monitor.record_attempt("call_llm", attempt=1, success=True)
    >>> monitor.get_success_rate("call_llm")
    1.0
    >>> print(monitor.report())
    ...
    """

    def __init__(self) -> None:
        # fn_name -> list of attempt records
        self._records: Dict[str, List[_AttemptRecord]] = defaultdict(list)

    # ------------------------------------------------------------------
    # Write API
    # ------------------------------------------------------------------

    def record_attempt(
        self,
        fn_name: str,
        attempt: int,
        success: bool,
        error: Optional[str] = None,
    ) -> None:
        """
        Record the outcome of a single attempt.

        Parameters
        ----------
        fn_name:
            Logical name of the callable being monitored (e.g. ``"call_openai"``).
        attempt:
            1-based attempt number.
        success:
            ``True`` if the attempt succeeded, ``False`` otherwise.
        error:
            Optional string representation of the exception (for failed attempts).
        """
        record = _AttemptRecord(
            fn_name=fn_name,
            attempt=attempt,
            success=success,
            error=error,
        )
        self._records[fn_name].append(record)

    def clear(self, fn_name: Optional[str] = None) -> None:
        """
        Discard collected records.

        Parameters
        ----------
        fn_name:
            If given, clear only that function's records.
            If ``None``, clear all records.
        """
        if fn_name is None:
            self._records.clear()
        else:
            self._records.pop(fn_name, None)

    # ------------------------------------------------------------------
    # Read API
    # ------------------------------------------------------------------

    def get_success_rate(self, fn_name: str) -> float:
        """
        Return the fraction of attempts that succeeded for *fn_name*.

        Returns ``0.0`` if no attempts have been recorded.

        Parameters
        ----------
        fn_name:
            Name of the callable to query.

        Returns
        -------
        float
            Value in ``[0.0, 1.0]``.
        """
        records = self._records.get(fn_name, [])
        if not records:
            return 0.0
        successes = sum(1 for r in records if r.success)
        return successes / len(records)

    def get_avg_attempts(self, fn_name: Optional[str] = None) -> float:
        """
        Return the mean attempt number across recorded calls.

        When a call eventually succeeds on attempt 3, that contributes 3
        to the average (all three individual attempt records are counted).

        Parameters
        ----------
        fn_name:
            If given, restrict to that function.
            If ``None``, compute across all functions.

        Returns
        -------
        float
            Mean attempt index, or ``0.0`` if no records.
        """
        if fn_name is not None:
            records = self._records.get(fn_name, [])
        else:
            records = [r for rlist in self._records.values() for r in rlist]

        if not records:
            return 0.0
        return sum(r.attempt for r in records) / len(records)

    def get_total_calls(self, fn_name: Optional[str] = None) -> int:
        """
        Return the total number of recorded attempt entries.

        Parameters
        ----------
        fn_name:
            Restrict to a specific function, or ``None`` for all.
        """
        if fn_name is not None:
            return len(self._records.get(fn_name, []))
        return sum(len(v) for v in self._records.values())

    def get_failure_count(self, fn_name: Optional[str] = None) -> int:
        """Return the number of failed attempts."""
        if fn_name is not None:
            records = self._records.get(fn_name, [])
        else:
            records = [r for rlist in self._records.values() for r in rlist]
        return sum(1 for r in records if not r.success)

    def function_names(self) -> list[str]:
        """Return a sorted list of all tracked function names."""
        return sorted(self._records.keys())

    # ------------------------------------------------------------------
    # Report
    # ------------------------------------------------------------------

    def report(self) -> str:
        """
        Return a formatted human-readable telemetry summary.

        Returns
        -------
        str
            Multi-line report suitable for logging or printing.

        Example output::

            ========================================
            RetryMonitor Report
            ========================================
            Function            Total  Success  FailRate  AvgAttempt
            ----------------------------------------
            call_openai            12     10     16.7%       1.8
            embed_text              5      5      0.0%       1.0
            ----------------------------------------
            TOTAL                  17     15     11.8%       1.6
            ========================================
        """
        lines: list[str] = []
        sep = "=" * 56
        thin = "-" * 56
        lines.append(sep)
        lines.append("RetryMonitor Report")
        lines.append(sep)
        header = f"{'Function':<24} {'Total':>6} {'Success':>8} {'FailRate':>9} {'AvgAttempt':>11}"
        lines.append(header)
        lines.append(thin)

        all_total = 0
        all_success = 0
        all_attempt_sum = 0.0

        for fn_name in self.function_names():
            records = self._records[fn_name]
            total = len(records)
            success = sum(1 for r in records if r.success)
            fail_rate = (total - success) / total * 100 if total else 0.0
            avg_attempt = sum(r.attempt for r in records) / total if total else 0.0

            all_total += total
            all_success += success
            all_attempt_sum += sum(r.attempt for r in records)

            lines.append(
                f"{fn_name:<24} {total:>6} {success:>8} {fail_rate:>8.1f}% {avg_attempt:>11.1f}"
            )

        lines.append(thin)
        if all_total:
            overall_fail = (all_total - all_success) / all_total * 100
            overall_avg = all_attempt_sum / all_total
        else:
            overall_fail = 0.0
            overall_avg = 0.0

        lines.append(
            f"{'TOTAL':<24} {all_total:>6} {all_success:>8} {overall_fail:>8.1f}% {overall_avg:>11.1f}"
        )
        lines.append(sep)
        return "\n".join(lines)

    def __repr__(self) -> str:
        fn_count = len(self._records)
        total = self.get_total_calls()
        return f"RetryMonitor(functions={fn_count}, total_attempts={total})"
