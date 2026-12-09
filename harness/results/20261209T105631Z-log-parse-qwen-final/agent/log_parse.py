"""Strict parser for a single line of structured log output.

Line format: ``<date> <time> <LEVEL> key=value [key=value ...]``
"""

import re

_WHITESPACE = " \t"

_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
_TIME_RE = re.compile(r"\d{2}:\d{2}:\d{2}")

_LEVELS = frozenset({"DEBUG", "INFO", "WARN", "ERROR"})
_ALLOWED_KEYS = frozenset({"user", "msg"})


def parse_log_line(line: str) -> dict | None:
    """Parse one log line and return its fields, or ``None`` if invalid.

    Never raises: any malformed input yields ``None``.
    """
    if not isinstance(line, str):
        return None

    n = len(line)
    pos = 0

    # --- First three tokens: date, time, level (space/tab separated). ---
    tokens = []
    for _ in range(3):
        while pos < n and line[pos] in _WHITESPACE:
            pos += 1
        if pos >= n:
            return None  # missing token (also covers empty/blank lines)
        start = pos
        while pos < n and line[pos] not in _WHITESPACE:
            pos += 1
        tokens.append(line[start:pos])

    date, time_token, level = tokens
    if _DATE_RE.fullmatch(date) is None:
        return None
    if _TIME_RE.fullmatch(time_token) is None:
        return None
    if level not in _LEVELS:
        return None

    # --- Remaining key=value fields. ---
    fields: dict[str, str] = {}
    while pos < n:
        if line[pos] in _WHITESPACE:
            pos += 1
            continue

        # Read the key up to '='; anything else here is junk.
        key_start = pos
        while pos < n and line[pos] not in _WHITESPACE and line[pos] != "=":
            pos += 1
        if pos >= n or line[pos] != "=":
            return None
        key = line[key_start:pos]
        if key not in _ALLOWED_KEYS or key in fields:
            return None  # unknown key or duplicate key
        pos += 1  # skip '='

        if pos < n and line[pos] == '"':
            close = line.find('"', pos + 1)
            if close == -1:
                return None  # unclosed quote
            fields[key] = line[pos + 1:close]
            pos = close + 1
        else:
            value_start = pos
            while pos < n and line[pos] not in _WHITESPACE:
                pos += 1
            fields[key] = line[value_start:pos]

    return {
        "ts": f"{date} {time_token}",
        "level": level,
        "user": fields.get("user"),
        "msg": fields.get("msg", ""),
    }
