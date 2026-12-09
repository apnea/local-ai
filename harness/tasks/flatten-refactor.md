# Task: flatten nested mappings (constrained rewrite)

<!-- harness metadata
expected_file: flatten.py
max_tokens: 1800
-->

The function below is in production but broken: it mutates the caller's data, crashes on
cyclic references, and handles empty containers and non-string keys inconsistently.

```python
def flatten(mapping, prefix="", sep="."):
    out = {}
    def walk(obj, path):
        if isinstance(obj, dict):
            for k, v in obj.items():
                new_path = f"{path}{sep}{k}" if path else f"{k}"
                if isinstance(v, dict):
                    walk(v, new_path)
                else:
                    out[new_path] = v
    walk(mapping, prefix)
    return out
```

Rewrite it from scratch as `flatten.py` implementing exactly this contract:

```python
def flatten(mapping, prefix="", sep=".") -> dict: ...
```

1. `mapping` must be a `dict`; anything else raises `TypeError`.
2. Nested `dict` values are flattened: leaf paths join keys with `sep`.
3. `list` and `tuple` values flatten to index paths (`"a.0.b"` for `{"a": [( {"b": 1} )]}`).
4. Empty `dict`/`list`/`tuple` containers are **omitted** from the result, wherever they
   appear.
5. Non-string keys are converted with `str()` before joining (so key `1` becomes `"1"`).
6. `prefix` (if non-empty) is prepended to every path, joined with `sep`.
7. The input must **not** be mutated in any way (no shared-substructure tricks that write
   through references).
8. A cyclic reference anywhere in the structure raises `ValueError` (message of your
   choice). Note: the *same* sub-object legitimately appearing twice is **not** a cycle
   and must work.
9. Leaf values keep their types (`None`, `bool`, `int`, `float`, strings, anything
   non-container).
10. `sep` may be any string, including multi-character ones.
11. Standard library only. Single file, importable as `from flatten import flatten`.

Output: the complete content of `flatten.py` only — no example usage, no explanations
outside the code.
