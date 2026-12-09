# Task: sliding-window rate limiter

<!-- harness metadata
expected_file: rate_limiter.py
max_tokens: 1500
-->

Write a single Python file `rate_limiter.py` implementing a sliding-window rate limiter.

```python
class RateLimiter:
    def __init__(self, max_requests: int, window_seconds: float): ...
    def allow(self, key: str, now: float) -> bool: ...
```

Exact semantics (the tests check these one by one):

1. `allow(key, now)` returns `True` if the request is permitted, `False` otherwise.
2. Each key has an independent window. A request is permitted if **fewer than
   `max_requests` requests were permitted** for that key in the half-open time window
   `(now - window_seconds, now]`.
3. **Only permitted requests count.** A denied request must not enter the window and must
   not extend it in any way.
4. Half-open boundary: a permitted request at time `t` still counts at any
   `now < t + window_seconds`; at `now == t + window_seconds` exactly, it is expired and
   does **not** count (the window `(now - window_seconds, now]` excludes its left edge).
5. The window slides: permitted requests expire individually by their own timestamps, so
   capacity frees up one request at a time as time passes.
6. `max_requests = 1` must work; `window_seconds` may be any positive float; timestamps
   are floats (fractional seconds).
7. The same `now` value may appear for many calls (multiple requests at the same instant).
8. No third-party dependencies, standard library only. Keep it a single file, importable
   as `from rate_limiter import RateLimiter`.

Output: the complete content of `rate_limiter.py` only — a brief module docstring is fine,
but no example usage, no `if __name__` block, no explanations outside the code.
