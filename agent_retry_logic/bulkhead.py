"""
Bulkhead pattern — concurrency limiter for AI agent API calls.

A bulkhead isolates a resource (e.g. an LLM endpoint) behind a fixed pool of
"slots".  When all slots are occupied, new callers are either rejected
immediately or queued for up to a configurable timeout.

This prevents one runaway workload from starving all other callers of the
same resource — exactly the failure mode that kills agent pipelines under
bursty load.

Usage
-----
    bulkhead = Bulkhead(max_concurrent=10, name="openai")

    # Synchronous
    result = bulkhead.call(my_fn, arg1, kwarg=v)

    # Async
    result = await bulkhead.call_async(my_async_fn, arg1, kwarg=v)

    # As a context manager
    with bulkhead:
        result = my_fn(arg1)
"""

from __future__ import annotations

import asyncio
import threading
from typing import Any, Callable, Optional, TypeVar

T = TypeVar("T")


class BulkheadFullError(RuntimeError):
    """Raised when the bulkhead has no available slots and the caller timed out."""

    def __init__(self, name: str, max_concurrent: int, timeout: float) -> None:
        self.name = name
        self.max_concurrent = max_concurrent
        self.timeout = timeout
        super().__init__(
            f"Bulkhead '{name}' is at capacity ({max_concurrent} concurrent calls). "
            f"Acquisition timed out after {timeout}s."
        )


class Bulkhead:
    """
    Thread-safe and asyncio-compatible concurrency limiter.

    Parameters
    ----------
    max_concurrent:
        Maximum number of simultaneous in-flight calls.
    name:
        Human-readable identifier for logging and error messages.
    timeout:
        Seconds to wait for a free slot before raising :exc:`BulkheadFullError`.
        ``0`` means fail immediately if no slot is available.
        ``None`` means wait indefinitely.

    Attributes
    ----------
    active_count:
        Number of calls currently holding a slot.
    rejected_count:
        Cumulative number of calls that were rejected due to timeout.
    """

    def __init__(
        self,
        max_concurrent: int = 10,
        name: str = "bulkhead",
        timeout: Optional[float] = 5.0,
    ) -> None:
        if max_concurrent < 1:
            raise ValueError(f"max_concurrent must be >= 1, got {max_concurrent}")
        self.max_concurrent = max_concurrent
        self.name = name
        self.timeout = timeout

        # Semaphores — one per concurrency domain
        self._sync_semaphore = threading.Semaphore(max_concurrent)
        self._async_semaphore: Optional[asyncio.Semaphore] = None  # lazy-init

        self._active = 0
        self._rejected = 0
        self._lock = threading.Lock()

    # ------------------------------------------------------------------
    # Counters
    # ------------------------------------------------------------------

    @property
    def active_count(self) -> int:
        with self._lock:
            return self._active

    @property
    def rejected_count(self) -> int:
        with self._lock:
            return self._rejected

    # ------------------------------------------------------------------
    # Synchronous API
    # ------------------------------------------------------------------

    def call(self, fn: Callable[..., T], *args: Any, **kwargs: Any) -> T:
        """
        Acquire a slot, execute *fn*, release the slot.

        Raises
        ------
        BulkheadFullError
            When no slot becomes available within ``timeout`` seconds.
        """
        acquired = self._sync_semaphore.acquire(
            timeout=self.timeout if self.timeout is not None else None
        )
        if not acquired:
            with self._lock:
                self._rejected += 1
            raise BulkheadFullError(
                name=self.name,
                max_concurrent=self.max_concurrent,
                timeout=self.timeout or 0.0,
            )
        with self._lock:
            self._active += 1
        try:
            return fn(*args, **kwargs)
        finally:
            with self._lock:
                self._active -= 1
            self._sync_semaphore.release()

    def __enter__(self) -> "Bulkhead":
        acquired = self._sync_semaphore.acquire(
            timeout=self.timeout if self.timeout is not None else None
        )
        if not acquired:
            with self._lock:
                self._rejected += 1
            raise BulkheadFullError(
                name=self.name,
                max_concurrent=self.max_concurrent,
                timeout=self.timeout or 0.0,
            )
        with self._lock:
            self._active += 1
        return self

    def __exit__(self, *_: Any) -> None:
        with self._lock:
            self._active -= 1
        self._sync_semaphore.release()

    # ------------------------------------------------------------------
    # Asynchronous API
    # ------------------------------------------------------------------

    def _get_async_semaphore(self) -> asyncio.Semaphore:
        """Lazily create the asyncio semaphore (must be called from async context)."""
        if self._async_semaphore is None:
            self._async_semaphore = asyncio.Semaphore(self.max_concurrent)
        return self._async_semaphore

    async def call_async(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        """
        Async variant: acquire a slot, await *fn*, release the slot.

        Works with both regular functions and coroutine functions.

        Raises
        ------
        BulkheadFullError
            When no slot becomes available within ``timeout`` seconds.
        """
        sem = self._get_async_semaphore()
        try:
            if self.timeout is not None:
                await asyncio.wait_for(sem.acquire(), timeout=self.timeout)
            else:
                await sem.acquire()
        except asyncio.TimeoutError:
            with self._lock:
                self._rejected += 1
            raise BulkheadFullError(
                name=self.name,
                max_concurrent=self.max_concurrent,
                timeout=self.timeout or 0.0,
            )

        with self._lock:
            self._active += 1
        try:
            if asyncio.iscoroutinefunction(fn):
                return await fn(*args, **kwargs)
            return fn(*args, **kwargs)
        finally:
            with self._lock:
                self._active -= 1
            sem.release()

    # ------------------------------------------------------------------
    # Dunder
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        return (
            f"Bulkhead(name={self.name!r}, max_concurrent={self.max_concurrent}, "
            f"active={self.active_count}, rejected={self.rejected_count}, "
            f"timeout={self.timeout}s)"
        )
