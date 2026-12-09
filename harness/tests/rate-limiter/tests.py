"""Tests for the rate-limiter task. Plain python, no pytest needed.

Run:  python3 tests.py <dir-containing-rate_limiter.py>
Exit code 0 = all pass; 1 = at least one failure. Prints one PASS/FAIL line per test.
"""
import sys
import os
import importlib.util

TARGET_DIR = sys.argv[1]
sys.path.insert(0, TARGET_DIR)
spec = importlib.util.spec_from_file_location(
    "rate_limiter", os.path.join(TARGET_DIR, "rate_limiter.py"))
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
RateLimiter = mod.RateLimiter

RESULTS = []


def test(fn):
    def wrapper():
        try:
            fn()
            RESULTS.append((fn.__name__, True, ""))
        except AssertionError as e:
            RESULTS.append((fn.__name__, False, str(e)))
        except Exception as e:
            RESULTS.append((fn.__name__, False, f"{type(e).__name__}: {e}"))
    wrapper.__name__ = fn.__name__
    TESTS.append(wrapper)
    return fn


TESTS = []


@test
def t01_first_request_allowed():
    rl = RateLimiter(3, 10.0)
    assert rl.allow("k", 100.0) is True


@test
def t02_fills_then_denies():
    rl = RateLimiter(3, 10.0)
    assert rl.allow("k", 1.0) is True
    assert rl.allow("k", 2.0) is True
    assert rl.allow("k", 3.0) is True
    assert rl.allow("k", 4.0) is False


@test
def t03_denial_does_not_count():
    rl = RateLimiter(2, 10.0)
    assert rl.allow("k", 1.0) is True
    assert rl.allow("k", 2.0) is True
    for t in (3.0, 4.0, 5.0):
        assert rl.allow("k", t) is False
    # at 10.999 the two originals (1.0, 2.0) are still inside (10.999-10=0.999 window start)
    assert rl.allow("k", 10.999) is False
    # at exactly 11.0 the request at 1.0 is expired -> one slot free
    assert rl.allow("k", 11.0) is True


@test
def t04_half_open_boundary_exact():
    rl = RateLimiter(1, 10.0)
    assert rl.allow("k", 5.0) is True
    assert rl.allow("k", 14.999) is False          # 5.0 still inside (14.999-10 < 5.0)
    assert rl.allow("k", 15.0) is True             # exactly expired


@test
def t05_just_inside_window_counts():
    rl = RateLimiter(1, 10.0)
    assert rl.allow("k", 5.0) is True
    assert rl.allow("k", 14.9999) is False


@test
def t06_independent_keys():
    rl = RateLimiter(1, 10.0)
    assert rl.allow("a", 1.0) is True
    assert rl.allow("b", 1.0) is True
    assert rl.allow("a", 2.0) is False
    assert rl.allow("b", 2.0) is False


@test
def t07_sliding_frees_one_by_one():
    rl = RateLimiter(3, 10.0)
    for i, t in enumerate((1.0, 2.0, 3.0)):
        assert rl.allow("k", t) is True
    assert rl.allow("k", 3.5) is False
    assert rl.allow("k", 11.0) is True             # 1.0 expired
    assert rl.allow("k", 11.1) is False            # 2.0, 3.0 still count
    assert rl.allow("k", 12.0) is True             # 2.0 expired
    assert rl.allow("k", 12.5) is False            # 3.0 + 11.0 + 12.0 = 3 in window


@test
def t08_max_one_request():
    rl = RateLimiter(1, 5.0)
    assert rl.allow("k", 0.0) is True
    assert rl.allow("k", 4.9) is False
    assert rl.allow("k", 5.0) is True


@test
def t09_large_window_allows_all():
    rl = RateLimiter(100, 1e9)
    for i in range(100):
        assert rl.allow("k", float(i)) is True
    assert rl.allow("k", 500.0) is False


@test
def t10_many_keys():
    rl = RateLimiter(1, 10.0)
    for i in range(50):
        assert rl.allow(f"key{i}", 1.0) is True
    for i in range(50):
        assert rl.allow(f"key{i}", 2.0) is False


@test
def t11_denied_calls_do_not_shift_window():
    rl = RateLimiter(1, 10.0)
    assert rl.allow("k", 0.0) is True
    for t in (1.0, 2.0, 3.0, 4.0):
        rl.allow("k", t)                            # all denied, must not matter
    assert rl.allow("k", 9.999) is False
    assert rl.allow("k", 10.0) is True              # only the 0.0 counted, now expired


@test
def t12_same_timestamp_burst():
    rl = RateLimiter(3, 10.0)
    assert rl.allow("k", 1.0) is True
    assert rl.allow("k", 1.0) is True
    assert rl.allow("k", 1.0) is True
    assert rl.allow("k", 1.0) is False


for fn in TESTS:
    fn()

passed = sum(1 for _, ok, _ in RESULTS if ok)
for name, ok, err in RESULTS:
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  ({err})" if err else ""))
print(f"\n{passed}/{len(RESULTS)} tests passed")
sys.exit(0 if passed == len(RESULTS) else 1)
