"""
Circuit Breaker implementation.

The circuit breaker prevents cascading failures by tracking consecutive errors
and temporarily refusing calls when a threshold is exceeded.

State machine
-------------

    CLOSED ──(failures >= threshold)──► OPEN
      ▲                                   │
      │                          (reset_timeout elapsed)
      │                                   ▼
      └──────(probe succeeds)────── HALF_OPEN
                                         │
                               (probe fails)
                                         │
                                         ▼
                                       OPEN  (reset timer restarts)

- CLOSED   : normal operation, all calls pass through.
- OPEN     : all calls are rejected immediately with CircuitOpenError.
- HALF_OPEN: one probe call is allowed through; success closes the circuit,
             failure reopens it.
"""

from __future__ import annotations

import time
from enum import Enum, auto
from threading import Lock
from typing import Any, Callable, Optional, TypeVar

from .errors import CircuitOpenError

T = TypeVar("T")


class CircuitState(Enum):
    CLOSED = auto()
    OPEN = auto()
    HALF_OPEN = auto()


class CircuitBreaker:
    """
    Thread-safe circuit breaker with configurable threshold and timeout.

    Parameters
    ----------
    name:
        Human-readable identifier used in error messages and repr.
    failure_threshold:
        Number of consecutive failures that trip the circuit to OPEN.
        Default: 5.
    reset_timeout:
        Seconds to wait in OPEN state before transitioning to HALF_OPEN.
        Default: 60.0.
    success_threshold:
        Number of consecutive successes in HALF_OPEN required to close the
        circuit again.  Default: 1.
    expected_exceptions:
        Tuple of exception types that count as failures.  Any other exception
        type is treated as a bug and re-raised without counting.
        Default: ``(Exception,)`` — all exceptions count.

    Usage
    -----
    >>> cb = CircuitBreaker(name="openai", failure_threshold=3, reset_timeout=30)
    >>> result = cb.call(my_api_function, arg1, kwarg=value)
    """

    def __init__(
        self,
        name: str = "circuit_breaker",
        failure_threshold: int = 5,
        reset_timeout: float = 60.0,
        success_threshold: int = 1,
        expected_exceptions: tuple[type[BaseException], ...] = (Exception,),
    ) -> None:
        self.name = name
        self.failure_threshold = failure_threshold
        self.reset_timeout = reset_timeout
        self.success_threshold = success_threshold
        self.expected_exceptions = expected_exceptions

        self._state: CircuitState = CircuitState.CLOSED
        self._failure_count: int = 0
        self._success_count: int = 0
        self._opened_at: Optional[float] = None
        self._lock = Lock()

    # ------------------------------------------------------------------
    # State queries
    # ------------------------------------------------------------------

    @property
    def state(self) -> CircuitState:
        """Current circuit state (re-evaluated on every access)."""
        with self._lock:
            return self._get_state_locked()

    def is_closed(self) -> bool:
        """Return ``True`` when the circuit is CLOSED (normal operation)."""
        return self.state == CircuitState.CLOSED

    def is_open(self) -> bool:
        """Return ``True`` when the circuit is OPEN (rejecting calls)."""
        return self.state == CircuitState.OPEN

    def is_half_open(self) -> bool:
        """Return ``True`` when one probe call is permitted."""
        return self.state == CircuitState.HALF_OPEN

    @property
    def failure_count(self) -> int:
        """Current consecutive failure count."""
        with self._lock:
            return self._failure_count

    # ------------------------------------------------------------------
    # Core call method
    # ------------------------------------------------------------------

    def call(self, fn: Callable[..., T], *args: Any, **kwargs: Any) -> T:
        """
        Execute *fn* if the circuit allows it.

        Parameters
        ----------
        fn:
            Callable to protect.
        *args, **kwargs:
            Forwarded verbatim to *fn*.

        Returns
        -------
        T
            Whatever *fn* returns on success.

        Raises
        ------
        CircuitOpenError
            When the circuit is OPEN and the reset timeout has not elapsed.
        Exception
            Whatever *fn* raises (after recording the failure).
        """
        with self._lock:
            current_state = self._get_state_locked()

            if current_state == CircuitState.OPEN:
                raise CircuitOpenError(
                    fn_name=getattr(fn, "__name__", repr(fn)),
                    failure_count=self._failure_count,
                    reset_timeout=self.reset_timeout,
                )

            # Allow the call in CLOSED or HALF_OPEN state
            # (lock released while fn executes to avoid deadlocks)

        try:
            result = fn(*args, **kwargs)
        except self.expected_exceptions as exc:
            self.record_failure()
            raise
        else:
            self.record_success()
            return result

    # ------------------------------------------------------------------
    # Manual state management
    # ------------------------------------------------------------------

    def record_success(self) -> None:
        """
        Signal that a call succeeded.

        In HALF_OPEN, successive successes (up to ``success_threshold``)
        transition the circuit back to CLOSED.
        """
        with self._lock:
            self._failure_count = 0
            if self._get_state_locked() == CircuitState.HALF_OPEN:
                self._success_count += 1
                if self._success_count >= self.success_threshold:
                    self._close_locked()
            else:
                self._success_count = 0

    def record_failure(self) -> None:
        """
        Signal that a call failed.

        Increments the failure counter and opens the circuit when the
        threshold is reached.  In HALF_OPEN, a single failure reopens
        immediately.
        """
        with self._lock:
            self._success_count = 0
            current = self._get_state_locked()
            if current in (CircuitState.CLOSED, CircuitState.HALF_OPEN):
                self._failure_count += 1
                if self._failure_count >= self.failure_threshold or current == CircuitState.HALF_OPEN:
                    self._open_locked()

    def reset(self) -> None:
        """
        Forcibly reset the circuit breaker to CLOSED state.

        Useful in tests or after a manual incident resolution.
        """
        with self._lock:
            self._close_locked()

    # ------------------------------------------------------------------
    # Internal helpers (must be called with _lock held)
    # ------------------------------------------------------------------

    def _get_state_locked(self) -> CircuitState:
        if self._state == CircuitState.OPEN:
            assert self._opened_at is not None
            if time.monotonic() - self._opened_at >= self.reset_timeout:
                # Transition to HALF_OPEN so the next call can probe
                self._state = CircuitState.HALF_OPEN
                self._failure_count = 0
                self._success_count = 0
        return self._state

    def _open_locked(self) -> None:
        self._state = CircuitState.OPEN
        self._opened_at = time.monotonic()
        self._success_count = 0

    def _close_locked(self) -> None:
        self._state = CircuitState.CLOSED
        self._failure_count = 0
        self._success_count = 0
        self._opened_at = None

    # ------------------------------------------------------------------
    # Dunder
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        return (
            f"CircuitBreaker(name={self.name!r}, state={self._state.name}, "
            f"failures={self._failure_count}/{self.failure_threshold}, "
            f"reset_timeout={self.reset_timeout}s)"
        )
