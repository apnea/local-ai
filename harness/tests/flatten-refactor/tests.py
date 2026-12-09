"""Tests for the flatten-refactor task. Plain python, no pytest needed.

Run:  python3 tests.py <dir-containing-flatten.py>
"""
import sys
import os
import copy
import importlib.util

TARGET_DIR = sys.argv[1]
sys.path.insert(0, TARGET_DIR)
spec = importlib.util.spec_from_file_location(
    "flatten", os.path.join(TARGET_DIR, "flatten.py"))
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
flatten = mod.flatten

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
def t01_flat_passthrough():
    assert flatten({"a": 1, "b": "x"}) == {"a": 1, "b": "x"}


@test
def t02_nested_dicts():
    assert flatten({"a": {"b": {"c": 1}}}) == {"a.b.c": 1}


@test
def t03_custom_sep():
    assert flatten({"a": {"b": 1}}, sep="/") == {"a/b": 1}


@test
def t04_prefix():
    assert flatten({"a": 1}, prefix="root") == {"root.a": 1}
    assert flatten({"a": {"b": 1}}, prefix="root") == {"root.a.b": 1}


@test
def t05_list_index_paths():
    assert flatten({"a": [10, 20]}) == {"a.0": 10, "a.1": 20}


@test
def t06_tuple_index_paths():
    assert flatten({"a": (10,)}) == {"a.0": 10}


@test
def t07_empty_dict_omitted():
    assert flatten({"a": {}, "b": 1}) == {"b": 1}
    assert flatten({"a": {"b": {}}}) == {}


@test
def t08_empty_list_omitted():
    assert flatten({"a": [], "b": 1}) == {"b": 1}
    assert flatten({"a": [[], {}]}) == {}


@test
def t09_non_str_keys():
    assert flatten({1: "x", ("t"): "y"}) == {"1": "x", "t": "y"}


@test
def t10_input_not_mutated():
    src = {"a": {"b": [1, {"c": 2}]}, "d": {}}
    snapshot = copy.deepcopy(src)
    flatten(src)
    assert src == snapshot


@test
def t11_no_shared_mutation_through_references():
    inner = {"x": 1}
    src = {"a": inner, "b": 2}
    out = flatten(src)
    out["a.x"] = 999
    assert inner["x"] == 1
    assert flatten(src) == {"a.x": 1, "b": 2}


@test
def t12_cycle_raises_valueerror():
    cyc = {}
    cyc["self"] = cyc
    try:
        flatten(cyc)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for cyclic mapping")


@test
def t13_shared_subtree_is_not_a_cycle():
    shared = {"x": 1}
    src = {"a": shared, "b": shared}
    assert flatten(src) == {"a.x": 1, "b.x": 1}


@test
def t14_top_level_scalar_typeerror():
    for bad in (5, "s", [1, 2], None):
        try:
            flatten(bad)
        except TypeError:
            continue
        raise AssertionError(f"expected TypeError for {bad!r}")


@test
def t15_multichar_sep():
    assert flatten({"a": {"b": 1}}, sep=" -> ") == {"a -> b": 1}


@test
def t16_deep_mixed_structure():
    src = {"a": {"b": [{"c": 1}, 2]}, "e": None}
    assert flatten(src) == {"a.b.0.c": 1, "a.b.1": 2, "e": None}


@test
def t17_leaf_types_preserved():
    src = {"n": None, "t": True, "f": 1.5, "s": "text"}
    assert flatten(src) == src


for fn in TESTS:
    fn()

passed = sum(1 for _, ok, _ in RESULTS if ok)
for name, ok, err in RESULTS:
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  ({err})" if err else ""))
print(f"\n{passed}/{len(RESULTS)} tests passed")
sys.exit(0 if passed == len(RESULTS) else 1)
