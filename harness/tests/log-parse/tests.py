"""Tests for the log-parse task. Plain python, no pytest needed.

Run:  python3 tests.py <dir-containing-log_parse.py>
"""
import sys
import os
import importlib.util

TARGET_DIR = sys.argv[1]
sys.path.insert(0, TARGET_DIR)
spec = importlib.util.spec_from_file_location(
    "log_parse", os.path.join(TARGET_DIR, "log_parse.py"))
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
parse = mod.parse_log_line

RESULTS = []
TESTS = []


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


@test
def t01_valid_basic():
    assert parse("2026-12-09 10:00:01 INFO user=alice msg=hello") == {
        "ts": "2026-12-09 10:00:01", "level": "INFO", "user": "alice", "msg": "hello"}


@test
def t02_quoted_msg_with_spaces():
    r = parse('2026-12-09 10:00:01 WARN user=bob msg="two words here"')
    assert r["msg"] == "two words here" and r["level"] == "WARN" and r["user"] == "bob"


@test
def t03_missing_user_is_none_missing_msg_empty():
    r = parse("2026-12-09 10:00:01 ERROR")
    assert r == {"ts": "2026-12-09 10:00:01", "level": "ERROR", "user": None, "msg": ""}


@test
def t04_empty_quoted_msg():
    r = parse('2026-12-09 10:00:01 INFO user=x msg=""')
    assert r["msg"] == ""


@test
def t05_quoted_user():
    r = parse('2026-12-09 10:00:01 DEBUG user="big guy" msg=ok')
    assert r["user"] == "big guy"


@test
def t06_unknown_level_invalid():
    assert parse("2026-12-09 10:00:01 TRACE user=a") is None
    assert parse("2026-12-09 10:00:01 info user=a") is None  # case-sensitive


@test
def t07_bad_date_shape():
    assert parse("2026-12 10:00:01 INFO") is None
    assert parse("yesterday 10:00:01 INFO") is None
    assert parse("2026-12-09T10:00:01 INFO") is None  # no space between date and time


@test
def t08_bad_time_shape():
    assert parse("2026-12-09 100001 INFO") is None
    assert parse("2026-12-09 10:00 INFO") is None


@test
def t09_date_not_range_validated():
    r = parse("2026-13-99 99:99:99 INFO")
    assert r["ts"] == "2026-13-99 99:99:99"


@test
def t10_unclosed_quote_invalid():
    assert parse('2026-12-09 10:00:01 INFO msg="never closed') is None


@test
def t11_unknown_key_invalid():
    assert parse("2026-12-09 10:00:01 INFO user=a color=red") is None


@test
def t12_duplicate_key_invalid():
    assert parse("2026-12-09 10:00:01 INFO user=a user=b") is None


@test
def t13_junk_after_closing_quote():
    assert parse('2026-12-09 10:00:01 INFO msg="ok" garbage') is None
    assert parse('2026-12-09 10:00:01 INFO msg="ok"junk') is None


@test
def t14_empty_and_whitespace_lines():
    assert parse("") is None
    assert parse("   ") is None
    assert parse("\t") is None


@test
def t15_extra_whitespace_between_tokens():
    r = parse("  2026-12-09 \t 10:00:01   INFO   user=a  msg=hi  ")
    assert r == {"ts": "2026-12-09 10:00:01", "level": "INFO",
                 "user": "a", "msg": "hi"}


@test
def t16_tabs_inside_quoted_value():
    r = parse('2026-12-09 10:00:01 INFO msg="has\ttab"')
    assert r["msg"] == "has\ttab"


@test
def t17_never_raises_on_garbage():
    for garbage in ("x", "=", 'msg="', "2026-12-09", '"" "', "INFO INFO INFO",
                    "2026-12-09 10:00:01 INFO user", "2026-12-09 10:00:01 INFO ="):
        assert parse(garbage) is None, garbage


for fn in TESTS:
    fn()

passed = sum(1 for _, ok, _ in RESULTS if ok)
for name, ok, err in RESULTS:
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  ({err})" if err else ""))
print(f"\n{passed}/{len(RESULTS)} tests passed")
sys.exit(0 if passed == len(RESULTS) else 1)
