"""
RetryManager — synchronous and asynchronous retry orchestrator.

RetryManager is the central coordinator that:
  1. Calls a function up to ``max_attempts`` times.
  2. Applies a configurable delay strategy between attempts.
  3. Optionally filters which exception types trigger a retry.
  4. Records every attempt in an attached RetryMonitor.
  5. Raises RetryExhausted when all attempts are consumed.

Design notes
------------
- Async and sync variants share the same logic; only the sleep primitive
  and the await differ.
- The caller may pass any callable as ``strategy``.  The built-in
  RetryStrategy methods all qualify.
- TransientError is always retried regardless of the ``exceptions`` list.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any, Callable, Optional, Tuple, Type, TypeVar

from .errors import RetryExhausted, TransientError
from .monitor import RetryMonitor
from .strategies import RetryStrategy

T = TypeVar("T")

# Default exception types that trigger a retry
_DEFAULT_EXCEPTIONS: Tuple[Type[BaseException], ...] = (Exception,)


class RetryManager:
    """
    Manage retry logic for synchronous and asynchronous callables.

    Parameters
    ----------
    strategy:
        A callable ``(attempt: int) -> float`` that returns the delay in
        seconds before *attempt* is executed.  The first attempt is 1.
        Defaults to exponential backoff with jitter.
    monitor:
        Optional :class:`~agent_retry_logic.monitor.RetryMonitor` instance.
        If ``None``, a private monitor is created automatically.

    Usage
    -----
    >>> rm = RetryManager()
    >>> result = rm.retry(my_function, max_attempts=5)

    >>> # Async variant
    >>> result = await rm.retry_async(my_async_function, max_attempts=3)
    """

    def __init__(
        self,
        strategy: Optional[Callable[[int], float]] = None,
        monitor: Optional[RetryMonitor] = None,
    ) -> None:
        self._strategy: Callable[[int], float] = strategy or (
            lambda attempt: RetryStrategy.exponential_with_jitter(attempt)
        )
        self._monitor: RetryMonitor = monitor or RetryMonitor()

    # ------------------------------------------------------------------
    # Public: synchronous
    # ------------------------------------------------------------------

    def retry(
        self,
        fn: Callable[..., T],
        *args: Any,
        max_attempts: int = 3,
        strategy: Optional[Callable[[int], float]] = None,
        exceptions: Tuple[Type[BaseException], ...] = _DEFAULT_EXCEPTIONS,
        **kwargs: Any,
    ) -> T:
        """
        Call *fn* with retry logic, blocking between attempts.

        Parameters
        ----------
        fn:
            The callable to execute and retry on failure.
        *args:
            Positional arguments forwarded to *fn*.
        max_attempts:
            Maximum total number of attempts (including the first).
            Must be >= 1.
        strategy:
            Per-call override for the delay strategy.  Falls back to the
            instance-level strategy when ``None``.
        exceptions:
            Tuple of exception classes that should trigger a retry.
            :class:`~agent_retry_logic.errors.TransientError` always retries
            regardless of this list.
        **kwargs:
            Keyword arguments forwarded to *fn*.

        Returns
        -------
        T
            Return value of *fn* on the first successful attempt.

        Raises
        ------
        RetryExhausted
            After *max_attempts* failures with no success.
        """
        if max_attempts < 1:
            raise ValueError(f"max_attempts must be >= 1, got {max_attempts}")

        delay_fn = strategy or self._strategy
        fn_name = getattr(fn, "__name__", repr(fn))
        last_exc: Optional[BaseException] = None

        for attempt in range(1, max_attempts + 1):
            try:
                result = fn(*args, **kwargs)
                self._monitor.record_attempt(fn_name, attempt=attempt, success=True)
                return result
            except BaseException as exc:
                last_exc = exc
                is_transient = isinstance(exc, TransientError)
                is_retryable = isinstance(exc, exceptions)

                self._monitor.record_attempt(
                    fn_name,
                    attempt=attempt,
                    success=False,
                    error=repr(exc),
                )

                if not (is_transient or is_retryable):
                    # Non-retryable — bubble up immediately
                    raise

                if attempt < max_attempts:
                    delay = delay_fn(attempt)
                    if delay > 0:
                        time.sleep(delay)

        raise RetryExhausted(
            fn_name=fn_name,
            attempts=max_attempts,
            last_error=last_exc,
        )

    # ------------------------------------------------------------------
    # Public: asynchronous
    # ------------------------------------------------------------------

    async def retry_async(
        self,
        fn: Callable[..., Any],
        *args: Any,
        max_attempts: int = 3,
        strategy: Optional[Callable[[int], float]] = None,
        exceptions: Tuple[Type[BaseException], ...] = _DEFAULT_EXCEPTIONS,
        **kwargs: Any,
    ) -> Any:
        """
        Async variant of :meth:`retry`.

        Uses ``asyncio.sleep`` between attempts so the event loop is not
        blocked.  *fn* may be either a regular callable or a coroutine
        function — both are handled automatically.

        Parameters
        ----------
        fn:
            Callable or coroutine function to execute and retry.
        *args:
            Positional arguments forwarded to *fn*.
        max_attempts:
            Maximum total number of attempts.
        strategy:
            Per-call delay strategy override.
        exceptions:
            Exception types that trigger a retry.
        **kwargs:
            Keyword arguments forwarded to *fn*.

        Returns
        -------
        Any
            Return value of *fn* on the first successful attempt.

        Raises
        ------
        RetryExhausted
            After *max_attempts* failures.
        """
        if max_attempts < 1:
            raise ValueError(f"max_attempts must be >= 1, got {max_attempts}")

        delay_fn = strategy or self._strategy
        fn_name = getattr(fn, "__name__", repr(fn))
        last_exc: Optional[BaseException] = None

        for attempt in range(1, max_attempts + 1):
            try:
                if asyncio.iscoroutinefunction(fn):
                    result = await fn(*args, **kwargs)
                else:
                    result = fn(*args, **kwargs)
                self._monitor.record_attempt(fn_name, attempt=attempt, success=True)
                return result
            except BaseException as exc:
                last_exc = exc
                is_transient = isinstance(exc, TransientError)
                is_retryable = isinstance(exc, exceptions)

                self._monitor.record_attempt(
                    fn_name,
                    attempt=attempt,
                    success=False,
                    error=repr(exc),
                )

                if not (is_transient or is_retryable):
                    raise

                if attempt < max_attempts:
                    delay = delay_fn(attempt)
                    if delay > 0:
                        await asyncio.sleep(delay)

        raise RetryExhausted(
            fn_name=fn_name,
            attempts=max_attempts,
            last_error=last_exc,
        )

    # ------------------------------------------------------------------
    # Stats & reset
    # ------------------------------------------------------------------

    def get_stats(self) -> RetryMonitor:
        """
        Return the underlying :class:`~agent_retry_logic.monitor.RetryMonitor`.

        You can call ``.report()`` on the result for a human-readable summary.
        """
        return self._monitor

    def reset(self) -> None:
        """Clear all recorded attempt data from the internal monitor."""
        self._monitor.clear()

    def __repr__(self) -> str:
        return (
            f"RetryManager(strategy={self._strategy!r}, "
            f"monitor={self._monitor!r})"
        )
