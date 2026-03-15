"""
Basic retry examples — RetryManager and @retry decorator.

Run with:
    python examples/basic_retry.py
"""

from __future__ import annotations

import asyncio
import random
import time

# ---------------------------------------------------------------------------
# Make sure the package is importable when running from the project root
# ---------------------------------------------------------------------------
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from agent_retry_logic import RetryManager, RetryStrategy
from agent_retry_logic.decorators import retry
from agent_retry_logic.errors import RetryExhausted, TransientError


# ---------------------------------------------------------------------------
# Simulated flaky AI API
# ---------------------------------------------------------------------------

_call_count = 0


def flaky_llm_call(prompt: str, fail_times: int = 2) -> str:
    """Simulates an LLM endpoint that fails the first *fail_times* calls."""
    global _call_count
    _call_count += 1
    if _call_count <= fail_times:
        raise IOError(f"[attempt {_call_count}] Simulated network error")
    return f"[LLM response to: {prompt!r}]"


async def async_flaky_call(value: int) -> int:
    """Async version: fails 50 % of the time."""
    await asyncio.sleep(0.01)
    if random.random() < 0.5:
        raise TransientError(RuntimeError("Async transient fault"))
    return value * 2


# ---------------------------------------------------------------------------
# Example 1: RetryManager — synchronous with exponential backoff + jitter
# ---------------------------------------------------------------------------

def example_sync_retry() -> None:
    print("\n" + "=" * 60)
    print("Example 1: Synchronous retry with exponential backoff + jitter")
    print("=" * 60)

    global _call_count
    _call_count = 0

    # Custom strategy: 0.05-second base delay (so the demo runs fast)
    fast_strategy = lambda attempt: RetryStrategy.exponential_with_jitter(
        attempt, base=0.05, max_delay=0.5, jitter_factor=0.2
    )

    manager = RetryManager(strategy=fast_strategy)

    try:
        result = manager.retry(
            flaky_llm_call,
            "What is the capital of France?",
            fail_times=2,
            max_attempts=5,
            exceptions=(IOError,),
        )
        print(f"  Result: {result}")
    except RetryExhausted as exc:
        print(f"  All attempts failed: {exc}")

    print("\n  Telemetry report:")
    print(manager.get_stats().report())


# ---------------------------------------------------------------------------
# Example 2: @retry decorator — simple usage
# ---------------------------------------------------------------------------

_decorator_calls = 0


@retry(max_attempts=4, strategy="exponential_jitter", exceptions=(ValueError,))
def parse_json_response(raw: str) -> dict:
    """Pretends to parse a response — fails twice with ValueError."""
    global _decorator_calls
    _decorator_calls += 1
    if _decorator_calls < 3:
        raise ValueError(f"[attempt {_decorator_calls}] Malformed JSON: {raw!r}")
    return {"parsed": True, "raw": raw, "attempt": _decorator_calls}


def example_decorator_retry() -> None:
    print("\n" + "=" * 60)
    print("Example 2: @retry decorator")
    print("=" * 60)

    global _decorator_calls
    _decorator_calls = 0

    result = parse_json_response('{"ok": true}')
    print(f"  Result: {result}")


# ---------------------------------------------------------------------------
# Example 3: RetryExhausted — all attempts consumed
# ---------------------------------------------------------------------------

def always_fails() -> None:
    raise RuntimeError("This service is permanently down")


def example_retry_exhausted() -> None:
    print("\n" + "=" * 60)
    print("Example 3: RetryExhausted — all attempts consumed")
    print("=" * 60)

    manager = RetryManager(strategy=lambda _: 0.01)  # near-zero delay for demo

    try:
        manager.retry(always_fails, max_attempts=3)
    except RetryExhausted as exc:
        print(f"  Caught RetryExhausted: {exc}")
        print(f"  Context: {exc.context}")


# ---------------------------------------------------------------------------
# Example 4: TransientError — always retried
# ---------------------------------------------------------------------------

_transient_count = 0


def transient_service_call() -> str:
    """Wraps its own error in TransientError so it is always retried."""
    global _transient_count
    _transient_count += 1
    if _transient_count < 3:
        raise TransientError(
            ConnectionResetError("Connection reset by peer"),
            context={"attempt": _transient_count},
        )
    return "Service responded successfully"


def example_transient_error() -> None:
    print("\n" + "=" * 60)
    print("Example 4: TransientError — bypasses exceptions allow-list")
    print("=" * 60)

    global _transient_count
    _transient_count = 0

    # Note: exceptions=() — nothing is retried UNLESS it is a TransientError
    manager = RetryManager(strategy=lambda _: 0.01)
    result = manager.retry(transient_service_call, max_attempts=5, exceptions=())
    print(f"  Result: {result!r}")


# ---------------------------------------------------------------------------
# Example 5: Async retry
# ---------------------------------------------------------------------------

async def example_async_retry() -> None:
    print("\n" + "=" * 60)
    print("Example 5: Async retry")
    print("=" * 60)

    manager = RetryManager(strategy=lambda _: 0.01)

    random.seed(42)
    results = []
    for value in range(1, 6):
        try:
            r = await manager.retry_async(async_flaky_call, value, max_attempts=6)
            results.append(r)
        except RetryExhausted as exc:
            print(f"  value={value} exhausted: {exc}")

    print(f"  Successful results: {results}")
    print("\n  Telemetry report:")
    print(manager.get_stats().report())


# ---------------------------------------------------------------------------
# Example 6: Custom strategy — linear backoff
# ---------------------------------------------------------------------------

def example_custom_strategy() -> None:
    print("\n" + "=" * 60)
    print("Example 6: Custom strategy — linear backoff")
    print("=" * 60)

    linear = lambda attempt: RetryStrategy.linear_backoff(attempt, delay=0.02)
    manager = RetryManager(strategy=linear)

    global _call_count
    _call_count = 0

    result = manager.retry(
        flaky_llm_call,
        "Linear backoff test",
        fail_times=3,
        max_attempts=5,
        exceptions=(IOError,),
    )
    print(f"  Result: {result!r}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    example_sync_retry()
    example_decorator_retry()
    example_retry_exhausted()
    example_transient_error()
    asyncio.run(example_async_retry())
    example_custom_strategy()
    print("\nAll basic retry examples completed.")


if __name__ == "__main__":
    main()
