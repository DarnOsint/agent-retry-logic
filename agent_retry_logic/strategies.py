"""
Retry delay strategies.

Every public function is a pure, stateless calculation that returns the number
of seconds a RetryManager should wait before the next attempt.  They are
intentionally dependency-free so they can be composed or unit-tested in
isolation.
"""

from __future__ import annotations

import math
import random


class RetryStrategy:
    """
    Namespace of static delay-calculation helpers.

    All methods are ``@staticmethod`` so they can be called directly on the
    class or on an instance without side-effects.

    Typical usage
    -------------
    >>> delay = RetryStrategy.exponential_backoff(attempt=3, base=0.5, max_delay=30)
    >>> delay = RetryStrategy.jitter(delay, factor=0.25)
    """

    # ------------------------------------------------------------------
    # Core strategies
    # ------------------------------------------------------------------

    @staticmethod
    def exponential_backoff(
        attempt: int,
        base: float = 1.0,
        max_delay: float = 60.0,
    ) -> float:
        """
        Return ``base * 2^(attempt - 1)`` capped at *max_delay*.

        Parameters
        ----------
        attempt:
            1-based attempt number (1 = first retry, 2 = second, …).
        base:
            Starting delay in seconds for attempt 1.
        max_delay:
            Hard ceiling on the returned value (seconds).

        Returns
        -------
        float
            Delay in seconds (>= 0, <= max_delay).

        Examples
        --------
        >>> RetryStrategy.exponential_backoff(1, base=1.0)
        1.0
        >>> RetryStrategy.exponential_backoff(4, base=1.0)
        8.0
        >>> RetryStrategy.exponential_backoff(10, base=1.0, max_delay=30.0)
        30.0
        """
        if attempt < 1:
            attempt = 1
        delay = base * math.pow(2, attempt - 1)
        return min(delay, max_delay)

    @staticmethod
    def linear_backoff(attempt: int, delay: float = 1.0) -> float:
        """
        Return ``delay * attempt``.

        Parameters
        ----------
        attempt:
            1-based attempt number.
        delay:
            Per-step increment in seconds.

        Returns
        -------
        float
            Delay in seconds (>= delay).

        Examples
        --------
        >>> RetryStrategy.linear_backoff(3, delay=2.0)
        6.0
        """
        if attempt < 1:
            attempt = 1
        return delay * attempt

    @staticmethod
    def constant(delay: float = 1.0) -> float:
        """
        Return a fixed *delay* regardless of the attempt number.

        Parameters
        ----------
        delay:
            Delay in seconds.

        Returns
        -------
        float

        Examples
        --------
        >>> RetryStrategy.constant(5.0)
        5.0
        """
        return max(0.0, delay)

    # ------------------------------------------------------------------
    # Jitter modifier
    # ------------------------------------------------------------------

    @staticmethod
    def jitter(delay: float, factor: float = 0.25) -> float:
        """
        Add uniformly-distributed random jitter to *delay*.

        The result is sampled from
        ``[delay * (1 - factor),  delay * (1 + factor)]``.

        Jitter prevents the *thundering-herd* problem where many agents
        retry at exactly the same moment after a shared failure.

        Parameters
        ----------
        delay:
            Base delay in seconds produced by one of the other strategies.
        factor:
            Fraction of *delay* used as the jitter window.
            0.25 means ±25 % of the base delay.
            Must be in ``[0, 1]``; values outside this range are clamped.

        Returns
        -------
        float
            Jittered delay in seconds (always >= 0).

        Examples
        --------
        >>> import random; random.seed(42)
        >>> RetryStrategy.jitter(10.0, factor=0.25)   # doctest: +SKIP
        9.484...
        """
        factor = max(0.0, min(1.0, factor))
        window = delay * factor
        jittered = delay + random.uniform(-window, window)
        return max(0.0, jittered)

    # ------------------------------------------------------------------
    # Convenience combinator
    # ------------------------------------------------------------------

    @staticmethod
    def exponential_with_jitter(
        attempt: int,
        base: float = 1.0,
        max_delay: float = 60.0,
        jitter_factor: float = 0.25,
    ) -> float:
        """
        Exponential back-off with full jitter — the recommended default.

        Combines :meth:`exponential_backoff` and :meth:`jitter` in a single
        call for convenience.

        Parameters
        ----------
        attempt:
            1-based attempt number.
        base:
            Starting delay.
        max_delay:
            Hard ceiling before jitter is applied.
        jitter_factor:
            Passed through to :meth:`jitter`.

        Returns
        -------
        float
            Jittered exponential delay (>= 0).
        """
        base_delay = RetryStrategy.exponential_backoff(attempt, base, max_delay)
        return RetryStrategy.jitter(base_delay, jitter_factor)
