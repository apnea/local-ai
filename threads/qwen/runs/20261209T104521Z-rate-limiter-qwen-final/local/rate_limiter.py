"""Sliding-window rate limiter."""

from collections import deque


class RateLimiter:
    def __init__(self, max_requests: int, window_seconds: float):
        self._max_requests = max_requests
        self._window_seconds = window_seconds
        self._timestamps: dict[str, deque[float]] = {}

    def allow(self, key: str, now: float) -> bool:
        if key not in self._timestamps:
            self._timestamps[key] = deque()

        timestamps = self._timestamps[key]
        cutoff = now - self._window_seconds

        # Evict expired entries from the left (oldest first).
        # The window is (now - window_seconds, now], so a timestamp
        # exactly equal to the cutoff is expired and must be removed.
        while timestamps and timestamps[0] <= cutoff:
            timestamps.popleft()

        if len(timestamps) < self._max_requests:
            timestamps.append(now)
            return True

        return False
