"""Sliding-window rate limiter.

Each key tracks the timestamps of its permitted requests. A request is
allowed when fewer than ``max_requests`` permitted requests fall inside the
half-open window ``(now - window_seconds, now]``; denied requests are never
recorded and never affect the window.
"""

from collections import defaultdict, deque


class RateLimiter:
    def __init__(self, max_requests: int, window_seconds: float):
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._windows = defaultdict(deque)

    def allow(self, key: str, now: float) -> bool:
        """Return True if the request is permitted, False otherwise."""
        window = self._windows[key]
        cutoff = now - self.window_seconds
        while window and window[0] <= cutoff:
            window.popleft()
        if len(window) < self.max_requests:
            window.append(now)
            return True
        return False
