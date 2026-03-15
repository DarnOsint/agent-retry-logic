"""
Decorators for declarative retry and circuit-breaker protection.

These decorators are thin wrappers around RetryManager and CircuitBreaker
that let you annotate functions instead of wrapping calls manually.

Usage
-----
    from agent_retry_logic.decorators import retry, circuit_breaker

    @retry(max_attempts=5, strategy="exponential", exceptions=(IOError, TimeoutError))
    def call_openai(prompt: str) -> str:
        ...

    @circuit_breaker(threshold=3, timeout=30)
    def call_embedding_service(text: str) -> list[float]:
        ...

    # Combinable — circuit_breaker should wrap the outermost layer
    @circuit_breaker(threshold=5, timeout=60)
    @retry(max_attempts=3)
    def resilient_call(payload: dict) -> dict:
        ...
"""

from __future__ import annotations

import asyncio
import functools
from typing import Any, Callable, Optional, Tuple, Type, TypeVar, Union

from .circuit_breaker import CircuitBreaker
from .errors import TransientError
from .retry import RetryManager
from .strategies import RetryStrategy

F = TypeVar("F", bound=Callable[..., Any])

# ---------------------------------------------------------------------------
# Strategy resolution
# ---------------------------------------------------------------------------

_STRATEGY_MAP: dict[str, Callable[[int], float]] = {
    "exponential": lambda attempt: RetryStrategy.exponential_backoff(attempt),
    "exponential_jitter": lambda attempt: RetryStrategy.exponential_with_jitter(attempt),
    "linear": lambda attempt: RetryStrategy.linear_backoff(attempt),
    "constant": lambda _: RetryStrategy.constant(1.0),
}


def _resolve_strategy(
    strategy: Union[str, Callable[[int], float], None]
) -> Callable[[int], float]:
    if strategy is None:
        return _STRATEGY_MAP["exponential_jitter"]
    if callable(strategy):
        return strategy
    if isinstance(strategy, str):
        resolved = _STRATEGY_MAP.get(strategy)
        if resolved is None:
            valid = ", ".join(f"'{k}'" for k in _STRATEGY_MAP)
            raise ValueError(
                f"Unknown strategy name {strategy!r}. Valid names: {valid}"
            )
        return resolved
    raise TypeError(
        f"strategy must be a string name or a callable, got {type(strategy).__name__!r}"
    )


# ---------------------------------------------------------------------------
# @retry
# ---------------------------------------------------------------------------

def retry(
    max_attempts: int = 3,
    strategy: Union[str, Callable[[int], float], None] = None,
    exceptions: Tuple[Type[BaseException], ...] = (Exception,),
) -> Callable[[F], F]:
    """
    Decorator that retries the wrapped function on failure.

    Can decorate both regular functions and ``async def`` coroutines.

    Parameters
    ----------
    max_attempts:
        Maximum total number of attempts (1 = no retries).
    strategy:
        Delay strategy.  One of ``'exponential'``, ``'exponential_jitter'``,
        ``'linear'``, ``'constant'``, or a custom ``(attempt: int) -> float``
        callable.  Defaults to ``'exponential_jitter'``.
    exceptions:
        Exception types that should trigger a retry.
        :class:`~agent_retry_logic.errors.TransientError` always retries.

    Returns
    -------
    Callable
        Decorated function with the same signature.

    Examples
    --------
    >>> @retry(max_attempts=4, strategy="exponential", exceptions=(IOError,))
    ... def fetch(url: str) -> bytes:
    ...     ...

    >>> @retry(max_attempts=3)
    ... async def async_fetch(url: str) -> bytes:
    ...     ...
    """
    delay_fn = _resolve_strategy(strategy)
    manager = RetryManager(strategy=delay_fn)

    def decorator(fn: F) -> F:
        if asyncio.iscoroutinefunction(fn):
            @functools.wraps(fn)
            async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
                return await manager.retry_async(
                    fn,
                    *args,
                    max_attempts=max_attempts,
                    exceptions=exceptions,
                    **kwargs,
                )
            return async_wrapper  # type: ignore[return-value]
        else:
            @functools.wraps(fn)
            def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
                return manager.retry(
                    fn,
                    *args,
                    max_attempts=max_attempts,
                    exceptions=exceptions,
                    **kwargs,
                )
            return sync_wrapper  # type: ignore[return-value]

    return decorator


# ---------------------------------------------------------------------------
# @circuit_breaker
# ---------------------------------------------------------------------------

def circuit_breaker(
    threshold: int = 5,
    timeout: float = 60.0,
    success_threshold: int = 1,
    name: Optional[str] = None,
    expected_exceptions: Tuple[Type[BaseException], ...] = (Exception,),
) -> Callable[[F], F]:
    """
    Decorator that protects the wrapped function with a circuit breaker.

    A single :class:`~agent_retry_logic.circuit_breaker.CircuitBreaker`
    instance is created per decorated function and shared across all calls
    to that function.

    Can decorate both regular functions and ``async def`` coroutines.

    Parameters
    ----------
    threshold:
        Consecutive failure count that opens the circuit.
    timeout:
        Seconds to wait before allowing a probe call (HALF_OPEN).
    success_threshold:
        Consecutive successes in HALF_OPEN required to close the circuit.
    name:
        Override the circuit breaker name.  Defaults to the function name.
    expected_exceptions:
        Exception types treated as failures.

    Returns
    -------
    Callable
        Decorated function with an attached ``.circuit_breaker`` attribute
        so callers can inspect or reset the breaker at runtime.

    Examples
    --------
    >>> @circuit_breaker(threshold=3, timeout=30)
    ... def call_api(payload: dict) -> dict:
    ...     ...

    >>> # Inspect state at runtime
    >>> call_api.circuit_breaker.is_open()
    False

    >>> # Force-reset after an incident
    >>> call_api.circuit_breaker.reset()
    """
    def decorator(fn: F) -> F:
        cb_name = name or getattr(fn, "__name__", "circuit_breaker")
        cb = CircuitBreaker(
            name=cb_name,
            failure_threshold=threshold,
            reset_timeout=timeout,
            success_threshold=success_threshold,
            expected_exceptions=expected_exceptions,
        )

        if asyncio.iscoroutinefunction(fn):
            @functools.wraps(fn)
            async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
                # Inline the circuit-breaker logic for async support
                from .errors import CircuitOpenError as _CircuitOpenError
                from .circuit_breaker import CircuitState

                with cb._lock:
                    current_state = cb._get_state_locked()
                    if current_state == CircuitState.OPEN:
                        raise _CircuitOpenError(
                            fn_name=cb_name,
                            failure_count=cb._failure_count,
                            reset_timeout=cb.reset_timeout,
                        )

                try:
                    result = await fn(*args, **kwargs)
                except expected_exceptions:
                    cb.record_failure()
                    raise
                else:
                    cb.record_success()
                    return result

            async_wrapper.circuit_breaker = cb  # type: ignore[attr-defined]
            return async_wrapper  # type: ignore[return-value]
        else:
            @functools.wraps(fn)
            def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
                return cb.call(fn, *args, **kwargs)

            sync_wrapper.circuit_breaker = cb  # type: ignore[attr-defined]
            return sync_wrapper  # type: ignore[return-value]

    return decorator
