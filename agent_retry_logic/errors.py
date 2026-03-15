"""
Custom exceptions for agent-retry-logic.

All exceptions carry context about the operation that failed so callers can
make informed decisions about logging, alerting, or escalating.
"""

from __future__ import annotations

from typing import Any, Optional


class AgentRetryError(Exception):
    """Base class for all agent-retry-logic exceptions."""

    def __init__(self, message: str, context: Optional[dict[str, Any]] = None) -> None:
        super().__init__(message)
        self.context: dict[str, Any] = context or {}

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}({str(self)!r}, context={self.context!r})"


class RetryExhausted(AgentRetryError):
    """
    Raised when all retry attempts have been consumed without success.

    Attributes:
        fn_name:      Name of the callable that was retried.
        attempts:     Total number of attempts made.
        last_error:   The exception raised on the final attempt.
    """

    def __init__(
        self,
        fn_name: str,
        attempts: int,
        last_error: Optional[BaseException] = None,
        context: Optional[dict[str, Any]] = None,
    ) -> None:
        ctx: dict[str, Any] = {
            "fn_name": fn_name,
            "attempts": attempts,
            "last_error": repr(last_error) if last_error else None,
        }
        if context:
            ctx.update(context)
        message = (
            f"'{fn_name}' failed after {attempts} attempt(s). "
            f"Last error: {last_error!r}"
        )
        super().__init__(message, ctx)
        self.fn_name = fn_name
        self.attempts = attempts
        self.last_error = last_error


class CircuitOpenError(AgentRetryError):
    """
    Raised when a call is attempted while the circuit breaker is OPEN.

    Attributes:
        fn_name:       Name of the protected callable.
        failure_count: Number of consecutive failures that opened the circuit.
        reset_timeout: Seconds until the circuit transitions to HALF-OPEN.
    """

    def __init__(
        self,
        fn_name: str,
        failure_count: int,
        reset_timeout: float,
        context: Optional[dict[str, Any]] = None,
    ) -> None:
        ctx: dict[str, Any] = {
            "fn_name": fn_name,
            "failure_count": failure_count,
            "reset_timeout_seconds": reset_timeout,
        }
        if context:
            ctx.update(context)
        message = (
            f"Circuit breaker is OPEN for '{fn_name}'. "
            f"{failure_count} consecutive failure(s). "
            f"Will retry after {reset_timeout}s."
        )
        super().__init__(message, ctx)
        self.fn_name = fn_name
        self.failure_count = failure_count
        self.reset_timeout = reset_timeout


class TransientError(AgentRetryError):
    """
    Wrapper for errors that are considered transient and safe to retry.

    Use this to signal to RetryManager that an exception should trigger
    a retry even if it is not in the explicit ``exceptions`` allow-list.

    Attributes:
        cause: The original exception being wrapped.
    """

    def __init__(
        self,
        cause: BaseException,
        context: Optional[dict[str, Any]] = None,
    ) -> None:
        ctx: dict[str, Any] = {"cause": repr(cause), "cause_type": type(cause).__name__}
        if context:
            ctx.update(context)
        message = f"Transient error (safe to retry): {cause!r}"
        super().__init__(message, ctx)
        self.cause = cause

    def __repr__(self) -> str:
        return f"TransientError(cause={self.cause!r}, context={self.context!r})"
