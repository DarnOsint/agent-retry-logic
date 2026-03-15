## 💖 Support This Project — Donations Keep It Free!

Built for the developer and AI agent community. If this saved you hours of work, please consider donating:

- **Bitcoin (BTC):** `bc1pzwa89e05x3ym25729tdduc0t77ktpe2xf24mwlw6ryamx3dz6v9q478eul`
- **Solana (SOL):** `DScse4Skd1JpW3sc7RrdMeJdZVkUpXw6X98B28Uv9Gmp`

Every contribution keeps this project free and actively maintained. Thank you! 🙏

---

# agent-retry-logic

A comprehensive retry and resilience library for AI agent API calls.

Handles the hard parts of calling LLM APIs, embedding services, and other
unreliable HTTP endpoints from within autonomous agent pipelines:
exponential backoff, full jitter, circuit breakers, bulkhead concurrency
limits, in-process telemetry, and rich custom exceptions — all with both
synchronous and async support.

---

## Features

- **Exponential backoff** with configurable base delay and ceiling
- **Full jitter** to prevent the thundering-herd problem
- **Linear and constant** delay strategies
- **Async and sync** retry via `RetryManager.retry()` / `retry_async()`
- **Circuit breaker** — CLOSED → OPEN → HALF_OPEN state machine, thread-safe
- **Bulkhead** — concurrency limiter (sync + async) with configurable timeout
- **`@retry` decorator** for declarative, annotation-based retry logic
- **`@circuit_breaker` decorator** — composable with `@retry`
- **`RetryMonitor`** — in-process telemetry: success rates, average attempts, full report
- **Rich exceptions** — `RetryExhausted`, `CircuitOpenError`, `TransientError` with structured context
- **Zero hard dependencies** (only `pydantic>=2.0` in requirements for downstream use)
- Fully typed with `py.typed` compatibility

---

## Installation

```bash
pip install -r requirements.txt
```

Or install directly from source:

```bash
git clone https://github.com/DarnOsint/agent-retry-logic.git
cd agent-retry-logic
pip install -e .
```

---

## Quick Start

### Imperative — RetryManager

```python
from agent_retry_logic import RetryManager, RetryStrategy

# Custom strategy: exponential backoff with jitter
strategy = lambda attempt: RetryStrategy.exponential_with_jitter(
    attempt, base=1.0, max_delay=30.0, jitter_factor=0.25
)

manager = RetryManager(strategy=strategy)

result = manager.retry(
    call_openai,
    prompt="Summarise this document",
    max_attempts=5,
    exceptions=(IOError, TimeoutError),
)

# Print telemetry
print(manager.get_stats().report())
```

### Declarative — @retry decorator

```python
from agent_retry_logic.decorators import retry

@retry(max_attempts=4, strategy="exponential_jitter", exceptions=(IOError,))
def call_embedding_service(text: str) -> list[float]:
    response = requests.post("https://api.example.com/embed", json={"text": text})
    response.raise_for_status()
    return response.json()["embedding"]
```

### Async support

```python
from agent_retry_logic import RetryManager

manager = RetryManager()

result = await manager.retry_async(
    async_call_llm,
    prompt="Hello",
    max_attempts=3,
)
```

```python
from agent_retry_logic.decorators import retry

@retry(max_attempts=3)
async def async_call_llm(prompt: str) -> str:
    async with aiohttp.ClientSession() as session:
        ...
```

---

## Circuit Breaker

```python
from agent_retry_logic import CircuitBreaker
from agent_retry_logic.errors import CircuitOpenError

cb = CircuitBreaker(
    name="openai",
    failure_threshold=5,   # open after 5 consecutive failures
    reset_timeout=60.0,    # try again after 60 s
    success_threshold=2,   # need 2 successes to close again
)

try:
    result = cb.call(call_openai, prompt="Hello")
except CircuitOpenError as exc:
    print(f"Circuit open — {exc.failure_count} failures, retry in {exc.reset_timeout}s")

# State inspection
cb.is_open()       # True / False
cb.is_half_open()  # True / False
cb.is_closed()     # True / False
cb.reset()         # force back to CLOSED
```

### @circuit_breaker decorator

```python
from agent_retry_logic.decorators import circuit_breaker

@circuit_breaker(threshold=5, timeout=60.0)
def call_api(payload: dict) -> dict:
    ...

# Inspect the live breaker at runtime
call_api.circuit_breaker.is_open()
call_api.circuit_breaker.reset()
```

### Composing @circuit_breaker and @retry

```python
from agent_retry_logic.decorators import circuit_breaker, retry

@circuit_breaker(threshold=5, timeout=60.0)
@retry(max_attempts=3, strategy="exponential_jitter", exceptions=(IOError,))
def resilient_llm_call(prompt: str) -> str:
    ...
```

The retry decorator runs first (inner); the circuit breaker sits outside and
opens if too many retry sequences fail in a row.

---

## Bulkhead — Concurrency Limiter

```python
from agent_retry_logic.bulkhead import Bulkhead, BulkheadFullError

# At most 10 simultaneous calls to the LLM endpoint
bulkhead = Bulkhead(max_concurrent=10, name="llm-pool", timeout=5.0)

# Imperative (sync)
result = bulkhead.call(call_openai, prompt="Hello")

# Context manager
with bulkhead:
    result = call_openai("Hello")

# Async
result = await bulkhead.call_async(async_call_openai, prompt="Hello")

# Stats
print(bulkhead.active_count)    # currently in-flight
print(bulkhead.rejected_count)  # rejected due to timeout
```

---

## Retry Strategies

```python
from agent_retry_logic import RetryStrategy

# Exponential backoff: base * 2^(attempt-1), capped at max_delay
RetryStrategy.exponential_backoff(attempt=3, base=1.0, max_delay=60.0)   # → 4.0 s

# Linear: delay * attempt
RetryStrategy.linear_backoff(attempt=3, delay=2.0)   # → 6.0 s

# Constant
RetryStrategy.constant(delay=5.0)   # → 5.0 s

# Jitter modifier (apply on top of any other strategy)
RetryStrategy.jitter(delay=10.0, factor=0.25)   # → ~7.5–12.5 s

# Exponential + jitter (recommended default)
RetryStrategy.exponential_with_jitter(
    attempt=3, base=1.0, max_delay=60.0, jitter_factor=0.25
)
```

Named strategy strings accepted by `@retry`:

| String | Description |
|---|---|
| `"exponential"` | Pure exponential backoff |
| `"exponential_jitter"` | Exponential + jitter (default) |
| `"linear"` | Linear growth |
| `"constant"` | Fixed 1 s delay |

---

## Custom Exceptions

```python
from agent_retry_logic.errors import RetryExhausted, CircuitOpenError, TransientError

# RetryExhausted — raised when max_attempts is consumed
try:
    manager.retry(call_api, max_attempts=3)
except RetryExhausted as exc:
    print(exc.fn_name)    # name of the function
    print(exc.attempts)   # how many were made
    print(exc.last_error) # the final exception
    print(exc.context)    # structured dict

# CircuitOpenError — raised when circuit is OPEN
try:
    cb.call(call_api)
except CircuitOpenError as exc:
    print(exc.failure_count)  # consecutive failures
    print(exc.reset_timeout)  # seconds until HALF_OPEN

# TransientError — always retried regardless of exceptions list
def my_fn():
    try:
        risky_operation()
    except SomeSpecificError as e:
        raise TransientError(e, context={"step": "risky_operation"})
```

---

## RetryMonitor — Telemetry

```python
from agent_retry_logic import RetryMonitor

monitor = RetryMonitor()

# RetryManager uses its own internal monitor; retrieve it:
stats = manager.get_stats()

stats.get_success_rate("call_openai")   # 0.0–1.0
stats.get_avg_attempts("call_openai")   # mean attempt number
stats.get_total_calls()                 # across all functions
stats.get_failure_count()

print(stats.report())
# ========================================================
# RetryMonitor Report
# ========================================================
# Function                 Total  Success  FailRate  AvgAttempt
# --------------------------------------------------------
# call_openai                 12       10     16.7%         1.8
# embed_text                   5        5      0.0%         1.0
# --------------------------------------------------------
# TOTAL                       17       15     11.8%         1.6
# ========================================================
```

---

## Project Structure

```
agent-retry-logic/
├── agent_retry_logic/
│   ├── __init__.py          # Public API surface
│   ├── retry.py             # RetryManager (sync + async)
│   ├── strategies.py        # RetryStrategy delay calculators
│   ├── circuit_breaker.py   # CircuitBreaker state machine
│   ├── bulkhead.py          # Bulkhead concurrency limiter
│   ├── decorators.py        # @retry and @circuit_breaker
│   ├── monitor.py           # RetryMonitor telemetry
│   └── errors.py            # Custom exceptions
├── examples/
│   ├── basic_retry.py       # RetryManager & @retry examples
│   └── circuit_breaker_demo.py  # CircuitBreaker & Bulkhead demos
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Running the Examples

```bash
# Basic retry, decorator, async, TransientError
python examples/basic_retry.py

# Circuit breaker, decorator composition, bulkhead
python examples/circuit_breaker_demo.py
```

---

## License

MIT License — see [LICENSE](LICENSE) for full text.

Copyright (c) 2025 DarnOsint
