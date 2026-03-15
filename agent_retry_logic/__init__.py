"""
agent-retry-logic
=================

A comprehensive retry and resilience library for AI agent API calls.

Provides:
  - Exponential backoff, linear backoff, constant delay, and full jitter
  - Synchronous and asynchronous retry via RetryManager
  - Thread-safe circuit breaker (CLOSED → OPEN → HALF_OPEN state machine)
  - Concurrency-limiting bulkhead pattern
  - ``@retry`` and ``@circuit_breaker`` decorators for declarative use
  - RetryMonitor for in-process telemetry and reporting
  - Rich custom exceptions with structured context

Quick start
-----------
    from agent_retry_logic import RetryManager, RetryStrategy
    from agent_retry_logic.decorators import retry, circuit_breaker
    from agent_retry_logic.circuit_breaker import CircuitBreaker
    from agent_retry_logic.bulkhead import Bulkhead

    # --- Imperative ---
    manager = RetryManager()
    result = manager.retry(call_openai, max_attempts=5)

    # --- Decorator ---
    @retry(max_attempts=4, strategy="exponential_jitter")
    def call_llm(prompt: str) -> str:
        ...

    @circuit_breaker(threshold=5, timeout=60)
    @retry(max_attempts=3)
    def resilient_call(payload: dict) -> dict:
        ...
"""

from .bulkhead import Bulkhead, BulkheadFullError
from .circuit_breaker import CircuitBreaker, CircuitState
from .decorators import circuit_breaker as circuit_breaker_decorator
from .decorators import retry as retry_decorator
from .errors import AgentRetryError, CircuitOpenError, RetryExhausted, TransientError
from .monitor import RetryMonitor
from .retry import RetryManager
from .strategies import RetryStrategy

__all__ = [
    # Core
    "RetryManager",
    "RetryStrategy",
    "RetryMonitor",
    # Circuit breaker
    "CircuitBreaker",
    "CircuitState",
    # Bulkhead
    "Bulkhead",
    "BulkheadFullError",
    # Decorators
    "retry_decorator",
    "circuit_breaker_decorator",
    # Exceptions
    "AgentRetryError",
    "RetryExhausted",
    "CircuitOpenError",
    "TransientError",
]

__version__ = "1.0.0"
__author__ = "DarnOsint"
__license__ = "MIT"
