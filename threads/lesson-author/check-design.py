#!/usr/bin/env python3
"""Mechanical conformance checks for a lesson-author design.md.

Checks the hard rules of the fixture spec (default-6-phase, B1, class size 1,
Coffee Culture) that can be verified without an LLM. Soft checks (Polish
diacritics) are marked. Prints PASS/FAIL lines (harness style) and exits 1 on
any FAIL. Full spec: run-env/lesson-spec.md, run-env/lesson-spec-shapes/.
"""
import argparse
import re
import sys

TITLES = [
    "Warm-Up & Glossary Review",
    "Vocabulary & Collocations",
    "Controlled Practice (Fact/Scenario Cards)",
    "Language Focus (Functional Grammar & Structures)",
    "Reading Context & Guided Role-Play / Task Force Simulation",
    "Feedback, Error Correction & Homework Wrap-up",
]
KB_FILES = [
    "coffee-culture-brewing.md",
    "coffee-culture-history.md",
    "coffee-culture-social.md",
]

results = []


def check(name, ok, detail=""):
    results.append((name, ok, detail))


def section(text, heading_re):
    """Text from a heading matching heading_re to the next '## ' heading."""
    m = re.search(rf"^(#+\s*[^\n]*{heading_re}[^\n]*)$", text, re.M | re.I)
    if not m:
        return None
    rest = text[m.end():]
    nxt = re.search(r"^#{1,6}\s+", rest, re.M)
    return rest[: nxt.start()] if nxt else rest


def table_rows(block):
    """Data rows of the first pipe table in block (no separators)."""
    rows = []
    for line in block.splitlines():
        s = line.strip()
        if s.startswith("|") and not re.match(r"^\|[\s:|-]+\|$", s):
            rows.append(s)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("design")
    ap.add_argument("--datecode", default="261213")
    a = ap.parse_args()
    text = open(a.design).read()
    lines = text.splitlines()

    # 1. H1 naming (spec: [YYMMDD]_B1_EN_[Topic] — Design, em dash)
    expected_h1 = f"# {a.datecode}_B1_EN_Coffee_Culture — Design"
    check(
        "H1 naming",
        lines and lines[0].strip() == expected_h1,
        f"first line: {lines[0].strip()!r}" if lines else "empty file",
    )

    # 2. Metadata fields (line-scoped: label and value must share one table row)
    meta_expect = [
        ("target language", r"english"),
        ("translation language", r"polish"),
        ("cefr", r"\bB1\b"),
        ("class size", r"\b1\b"),
        ("date code", a.datecode),
        ("shape", r"default-6-phase"),
        ("spec version", r"\d"),
        ("content sources", r"\S"),
    ]
    for label, val in meta_expect:
        ok = any(
            re.search(label, ln, re.I) and re.search(val, ln.split("|", 2)[-1], re.I)
            for ln in lines
            if "|" in ln
        )
        check(f"metadata: {label}", ok)

    # 3. Timetable: 6 canonical titles verbatim, minutes sum to 60
    for t in TITLES:
        check(f"timetable title verbatim: {t[:30]}…", re.escape(t) and re.search(re.escape(t), text) is not None)
    tt = section(text, "timetable") or ""
    mins = [int(m) for m in re.findall(r"\|\s*\d\s*\|\s*\d{2}:\d{2}\s*[–-]\s*\d{2}:\d{2}\s*\|\s*(\d+)\s*\|", tt)]
    check("timetable: 6 phases", len(mins) == 6, f"found {len(mins)} phase rows")
    check("timetable: minutes sum to 60", sum(mins) == 60, f"sum={sum(mins)} of {mins}")

    # 4. Vocabulary: 15 terms in a table under a vocabulary heading
    voc = section(text, "vocabular")
    if voc is None:
        check("vocabulary: section exists", False)
    else:
        rows = table_rows(voc)
        n = max(0, len(rows) - 1)  # first row is the table header
        check("vocabulary: 15 terms (B1)", n == 15, f"found {n} data rows")
        polish = re.search(r"[ąćęłńóśźż]", voc, re.I) is not None
        check("vocabulary: Polish glosses present (soft)", polish)

    # 5. Structures: >= 3 enumerated items under a structures heading
    st = section(text, "structure")
    if st is None:
        check("structures: section exists", False)
    else:
        items = len(re.findall(r"^\s*(?:\d+\.|[-*])\s+\S", st, re.M))
        check("structures: >= 3 listed", items >= 3, f"found {items}")

    # 6. Objectives: can-do abilities mapped to phases
    ob = section(text, "objective")
    if ob is None:
        check("objectives: section exists", False)
    else:
        mapped = len(re.findall(r"\(\s*Phases?\s*\d(?:\s*[–-]\s*\d)?\s*\)", ob, re.I))
        check("objectives: >= 5 mapped to phases", mapped >= 5, f"found {mapped}")

    # 7. Content sources cite the fixture KB files
    for f in KB_FILES:
        check(f"content sources cite {f}", f in text)

    fails = 0
    for name, ok, detail in results:
        tag = "PASS" if ok else "FAIL"
        if not ok:
            fails += 1
        print(f"{tag} {name}" + (f"  [{detail}]" if detail and not ok else ""))
    print(f"\n{len(results) - fails}/{len(results)} checks passed")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
