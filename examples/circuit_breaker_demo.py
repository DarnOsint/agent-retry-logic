"""
Circuit breaker and bulkhead demonstrations.

Run with:
    python examples/circuit_breaker_demo.py
"""

from __future__ import annotations

import asyncio
import time
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from agent_retry_logic import CircuitBreaker, CircuitState
from agent_retry_logic.bulkhead import Bulkhead, BulkheadFullError
from agent_retry_logic.decorators import circuit_breaker, retry
from agent_retry_logic.errors import CircuitOpenError, RetryExhausted


# ---------------------------------------------------------------------------
# Simulated downstream service
# ---------------------------------------------------------------------------

class DownstreamService:
    """Simulates an AI embedding endpoint with controllable availability."""

    def __init__(self) -> None:
        self.available = True
        self._call_count = 0

    def embed(self, text: str) -> list[float]:
        self._call_count += 1
        if not self.available:
            raise ConnectionError(f"[call #{self._call_count}] Service unavailable")
        return [float(ord(c)) / 255.0 for c in text[:4]]  # toy embedding

    @property
    def call_count(self) -> int:
        return self._call_count


# ---------------------------------------------------------------------------
# Example 1: CircuitBreaker — manual usage
# ---------------------------------------------------------------------------

def example_manual_circuit_breaker() -> None:
    print("\n" + "=" * 60)
    print("Example 1: CircuitBreaker — manual call() usage")
    print("=" * 60)

    service = DownstreamService()
    cb = CircuitBreaker(
        name="embedding-service",
        failure_threshold=3,
        reset_timeout=1.0,   # 1 s for demo speed
        success_threshold=1,
    )

    print(f"\n  Initial state: {cb.state.name}")

    # --- Normal calls ---
    for i in range(3):
        result = cb.call(service.embed, f"text-{i}")
        print(f"  call {i+1}: OK → {result[:2]}...")

    # --- Take the service down ---
    print("\n  [Service going offline]")
    service.available = False

    # Fail up to threshold
    for i in range(4):
        try:
            cb.call(service.embed, "failing text")
        except CircuitOpenError as exc:
            print(f"  call {i+4}: OPEN — {exc}")
        except ConnectionError as exc:
            print(f"  call {i+4}: Failure recorded — {exc}")

    print(f"\n  State after failures: {cb.state.name}")
    print(f"  Failure count: {cb.failure_count}")

    # --- Wait for reset timeout ---
    print("\n  [Waiting 1.1 s for reset timeout…]")
    time.sleep(1.1)
    print(f"  State after timeout: {cb.state.name}")

    # --- Restore service and probe ---
    service.available = True
    print("\n  [Service restored — probe call]")
    result = cb.call(service.embed, "probe text")
    print(f"  Probe result: {result[:2]}...")
    print(f"  State after success: {cb.state.name}")


# ---------------------------------------------------------------------------
# Example 2: @circuit_breaker decorator
# ---------------------------------------------------------------------------

_svc = DownstreamService()
_fail_at: set[int] = set()
_call_idx = 0


@circuit_breaker(threshold=3, timeout=1.0, name="decorator-demo")
def protected_embed(text: str) -> list[float]:
    global _call_idx
    _call_idx += 1
    if _call_idx in _fail_at:
        raise RuntimeError(f"Injected failure at call {_call_idx}")
    return _svc.embed(text)


def example_decorator_circuit_breaker() -> None:
    print("\n" + "=" * 60)
    print("Example 2: @circuit_breaker decorator")
    print("=" * 60)

    global _fail_at, _call_idx
    _fail_at = {2, 3, 4}   # fail on calls 2, 3, 4
    _call_idx = 0

    for i in range(8):
        try:
            result = protected_embed(f"sample-{i}")
            print(f"  call {i+1}: OK → {result[:2]}...")
        except CircuitOpenError as exc:
            print(f"  call {i+1}: CIRCUIT OPEN — {exc.context['failure_count']} failures")
        except RuntimeError as exc:
            print(f"  call {i+1}: RuntimeError — {exc}")

    # Inspect the breaker via the attached attribute
    cb = protected_embed.circuit_breaker
    print(f"\n  Breaker state: {cb.state.name}")
    print(f"  Breaker repr:  {cb!r}")


# ---------------------------------------------------------------------------
# Example 3: circuit_breaker + retry composed
# ---------------------------------------------------------------------------

_combined_calls = 0


@circuit_breaker(threshold=5, timeout=60.0, name="combined")
@retry(max_attempts=3, strategy="exponential_jitter", exceptions=(IOError,))
def resilient_api_call(payload: str) -> str:
    global _combined_calls
    _combined_calls += 1
    if _combined_calls < 4:
        raise IOError(f"Transient network error #{_combined_calls}")
    return f"Success on attempt #{_combined_calls}"


def example_combined() -> None:
    print("\n" + "=" * 60)
    print("Example 3: @circuit_breaker + @retry composed")
    print("=" * 60)

    global _combined_calls
    _combined_calls = 0

    try:
        result = resilient_api_call("my-payload")
        print(f"  Result: {result!r}")
    except RetryExhausted as exc:
        print(f"  RetryExhausted: {exc}")
    except CircuitOpenError as exc:
        print(f"  CircuitOpen: {exc}")


# ---------------------------------------------------------------------------
# Example 4: Bulkhead — concurrency limiter
# ---------------------------------------------------------------------------

def example_bulkhead_sync() -> None:
    print("\n" + "=" * 60)
    print("Example 4: Bulkhead — sync concurrency limit")
    print("=" * 60)

    import threading

    bulkhead = Bulkhead(max_concurrent=3, name="llm-pool", timeout=0.2)
    results: list[str] = []
    errors: list[str] = []
    lock = threading.Lock()

    def task(idx: int) -> None:
        try:
            def work() -> str:
                time.sleep(0.1)
                return f"task-{idx}-done"

            r = bulkhead.call(work)
            with lock:
                results.append(r)
        except BulkheadFullError as exc:
            with lock:
                errors.append(f"task-{idx}: {exc}")

    threads = [threading.Thread(target=task, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    print(f"  Completed tasks : {sorted(results)}")
    print(f"  Rejected tasks  : {len(errors)}")
    print(f"  Bulkhead repr   : {bulkhead!r}")


# ---------------------------------------------------------------------------
# Example 5: Bulkhead — async
# ---------------------------------------------------------------------------

async def example_bulkhead_async() -> None:
    print("\n" + "=" * 60)
    print("Example 5: Bulkhead — async concurrency limit")
    print("=" * 60)

    bulkhead = Bulkhead(max_concurrent=4, name="async-pool", timeout=0.5)

    async def async_task(idx: int) -> str:
        await asyncio.sleep(0.05)
        return f"async-task-{idx}"

    tasks = [bulkhead.call_async(async_task, i) for i in range(10)]
    results = await asyncio.gather(*tasks, return_exceptions=True)

    completed = [r for r in results if isinstance(r, str)]
    rejected = [r for r in results if isinstance(r, BulkheadFullError)]

    print(f"  Completed: {len(completed)}")
    print(f"  Rejected : {len(rejected)}")
    print(f"  Bulkhead : {bulkhead!r}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    example_manual_circuit_breaker()
    example_decorator_circuit_breaker()
    example_combined()
    example_bulkhead_sync()
    asyncio.run(example_bulkhead_async())
    print("\nAll circuit breaker / bulkhead examples completed.")


if __name__ == "__main__":
    main()
