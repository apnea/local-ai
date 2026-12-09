import re


def parse_log_line(line: str) -> dict | None:
    if not line or not line.strip():
        return None

    tokens = line.split()
    if len(tokens) < 3:
        return None

    # Rule 1: date and time
    if not re.fullmatch(r'\d{4}-\d{2}-\d{2}', tokens[0]):
        return None
    if not re.fullmatch(r'\d{2}:\d{2}:\d{2}', tokens[1]):
        return None

    ts = tokens[0] + " " + tokens[1]

    # Rule 2: level
    level = tokens[2]
    if level not in ("DEBUG", "INFO", "WARN", "ERROR"):
        return None

    # Rule 3: key=value fields
    rest = line.split(None, 3)
    if len(rest) < 4:
        fields_str = ""
    else:
        fields_str = rest[3]

    user = None
    msg = ""
    seen_keys = set()

    if fields_str.strip():
        pos = 0
        length = len(fields_str)

        while pos < length:
            # skip whitespace
            while pos < length and fields_str[pos] in (' ', '\t'):
                pos += 1
            if pos >= length:
                break

            # find '='
            eq = fields_str.find('=', pos)
            if eq == -1:
                return None

            key = fields_str[pos:eq]
            if key not in ("user", "msg"):
                return None
            if key in seen_keys:
                return None
            seen_keys.add(key)

            pos = eq + 1
            if pos >= length:
                # key= with no value at end of string
                value = ""
            elif fields_str[pos] == '"':
                # quoted value
                pos += 1  # skip opening quote
                end_quote = fields_str.find('"', pos)
                if end_quote == -1:
                    return None  # unclosed quote
                value = fields_str[pos:end_quote]
                pos = end_quote + 1
                # junk after closing quote check
                while pos < length and fields_str[pos] in (' ', '\t'):
                    pos += 1
                if pos < length:
                    # must be start of a new key= pair
                    next_eq = fields_str.find('=', pos)
                    if next_eq == -1:
                        return None
                    next_key = fields_str[pos:next_eq]
                    if next_key not in ("user", "msg"):
                        return None
            else:
                # unquoted value — ends at whitespace or end of string
                start = pos
                while pos < length and fields_str[pos] not in (' ', '\t'):
                    pos += 1
                value = fields_str[start:pos]

            if key == "user":
                user = value
            else:
                msg = value

    return {"ts": ts, "level": level, "user": user, "msg": msg}
