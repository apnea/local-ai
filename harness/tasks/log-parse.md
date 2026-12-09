# Task: strict log-line parser

<!-- harness metadata
expected_file: log_parse.py
max_tokens: 1500
-->

Write a single Python file `log_parse.py` implementing a **strict** parser for one line of a
structured log:

```python
def parse_log_line(line: str) -> dict | None: ...
```

A valid line has the exact structure:

```
<date> <time> <LEVEL> key=value [key=value ...]
```

Parsing rules — the tests check these one by one:

1. Tokens are separated by whitespace (spaces/tabs, any amount). The first token is a date
   matching `\d{4}-\d{2}-\d{2}`, the second a time matching `\d{2}:\d{2}:\d{2}`. They are
   **not** range-validated: `2026-13-99` is a fine date string. Store as `ts`, the string
   `"date time"` with a single space.
2. The third token is a level and must be exactly one of `DEBUG`, `INFO`, `WARN`, `ERROR`
   (case-sensitive). Anything else makes the line invalid. Store as `level`.
3. The rest of the line is zero or more `key=value` fields separated by whitespace.
   - Allowed keys: `user` and `msg` only. Any other key makes the whole line invalid.
   - A **duplicate** key makes the whole line invalid.
   - A value may be unquoted (ends at whitespace, may be empty only as `key=`) or quoted
     with `"` (may contain spaces; ends at the next `"`).
   - An **unclosed quote** makes the line invalid.
   - Junk after a closing quote (anything that is not whitespace or a new `key=`) makes
     the line invalid.
4. Return a `dict` with exactly these keys: `ts` (str), `level` (str), `user` (the string
   value if a `user` field was present, else `None`), `msg` (the string value if a `msg`
   field was present, else `""`).
5. An empty or all-whitespace line is invalid → return `None`. Every rule violation above
   → return `None`. Never raise; return `None` for anything unparseable.
6. Standard library only. Single file, importable as `from log_parse import parse_log_line`.

Output: the complete content of `log_parse.py` only — no example usage, no explanations
outside the code.
