"""External tests for the measure script's `variants` seam (ticket #08).

Per the ticket: a sweep-only fixed-window text splitter (256/512/1024 token
windows) over the text corpus, plus a code variant with the plugin's metadata
header stripped from chunk text. Variants derive from frozen corpora
(corpus-jsonl/1) client-side — the plugin store is not touched and its
chunker stays the owner of the original chunking. Tests drive the CLI over
hand-written frozen corpora; no plugin store, no ollama, no VRAM, no network.

Run: python3 -m unittest discover -s threads/embeddings/tests
"""

import hashlib
import json
import subprocess
import tempfile
import unittest
from pathlib import Path

THREAD = Path(__file__).resolve().parent.parent
SCRIPT = THREAD / "measure-embeddings.py"


def sha16(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def run_cli(*args):
    return subprocess.run(
        ["python3", str(SCRIPT), *args], capture_output=True, text=True
    )


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def write_parent(path, workload, units):
    """Write a minimal frozen corpus (corpus-jsonl/1): a provenance line,
    then one line per unit. units: dicts with at least id/text."""
    prov = {"schema": "corpus-jsonl/1", "record": "provenance", "workload": workload}
    lines = [json.dumps(prov)] + [json.dumps(u) for u in units]
    path.write_text("".join(line + "\n" for line in lines), encoding="utf-8")


def text_unit(uid, text, **meta):
    unit = {
        "record": "unit", "id": uid, "workload": "text", "text": text,
        "file_path": "docs/a.md", "node_type": "block", "name": None,
        "language": "markdown", "start_line": 1, "end_line": 4,
    }
    unit.update(meta)
    return unit


class VariantsWindow(unittest.TestCase):
    """The fixed-window arm: text corpus re-chunked into N-word windows."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.parent = Path(self.tmp.name) / "text.jsonl"
        self.out = Path(self.tmp.name) / "text-512.jsonl"
        # Ten words: window 4 splits 4/4/2; internal newlines must survive
        # inside a window.
        self.unit_text = "alpha beta\ngamma delta epsilon zeta eta theta iota kappa"
        write_parent(self.parent, "text", [
            text_unit("p" + "0" * 15, self.unit_text),
        ])

    def export(self, *extra):
        return run_cli(
            "variants", "--corpus", str(self.parent), "--out", str(self.out), *extra
        )

    def test_window_export_writes_hash_keyed_windows_with_traceability(self):
        proc = self.export("--window", "4")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        lines = read_jsonl(self.out)
        prov = [l for l in lines if l.get("record") == "provenance"]
        units = [l for l in lines if l.get("record") == "unit"]
        self.assertEqual(len(prov), 1)
        self.assertEqual(prov[0]["schema"], "corpus-jsonl/1")
        self.assertEqual(len(units), 3)
        # Windows are raw slices between word boundaries: window 0 keeps the
        # parent text's internal newline, boundary whitespace is dropped.
        want_windows = [
            "alpha beta\ngamma delta",
            "epsilon zeta eta theta",
            "iota kappa",
        ]
        by_id = {u["id"]: u for u in units}
        self.assertEqual(
            sorted(by_id), sorted(sha16(w) for w in want_windows)
        )
        for i, want_text in enumerate(want_windows):
            got = by_id[sha16(want_text)]
            self.assertEqual(got["text"], want_text)
            self.assertEqual(got["workload"], "text")
            # Traceability to the frozen parent unit.
            self.assertEqual(got["parent_id"], "p" + "0" * 15)
            self.assertEqual(got["window_index"], i)
            # Parent metadata is inherited for context.
            self.assertEqual(got["file_path"], "docs/a.md")
            self.assertEqual(got["start_line"], 1)
        self.assertEqual(prov[0]["parent"]["units"], 1)
        self.assertEqual(prov[0]["parent"]["sha256"],
                         hashlib.sha256(self.parent.read_bytes()).hexdigest())
        self.assertEqual(prov[0]["transform"]["window_words"], 4)
        self.assertEqual(prov[0]["counts"], {"derived_rows": 3, "units": 3})

    def test_unit_shorter_than_window_passes_through_with_parent_id(self):
        short_text = "only three words here"
        # Parent ids are content hashes in real corpora, so a passthrough
        # window (window text == parent text) hashes to the parent's id.
        short = text_unit(sha16(short_text), short_text, file_path="docs/b.md")
        write_parent(self.parent, "text", [short])
        proc = self.export("--window", "512")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        units = [l for l in read_jsonl(self.out) if l.get("record") == "unit"]
        self.assertEqual(len(units), 1)
        unit = units[0]
        self.assertEqual(unit["text"], short_text)
        self.assertEqual(unit["id"], sha16(short_text))
        self.assertEqual(unit["parent_id"], sha16(short_text))
        self.assertEqual(unit["window_index"], 0)

    def test_idempotent_rerun_is_byte_identical(self):
        self.assertEqual(self.export("--window", "4").returncode, 0)
        first = self.out.read_bytes()
        self.assertEqual(self.export("--window", "4").returncode, 0)
        self.assertEqual(self.out.read_bytes(), first)

    def test_identical_windows_from_two_parents_dedupe_to_min_parent(self):
        # The same 6-word text in two parents yields two identical windows
        # each; both dedupe (4 derived rows -> 2 units) and the shared
        # window's representative is the min parent id.
        dup = "same four words here"
        write_parent(self.parent, "text", [
            text_unit("t" + "a" * 15, dup + " tail words", file_path="docs/a.md"),
            text_unit("t" + "b" * 15, dup + " tail words", file_path="docs/b.md"),
        ])
        proc = self.export("--window", "4")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        lines = read_jsonl(self.out)
        units = [l for l in lines if l.get("record") == "unit"]
        prov = [l for l in lines if l.get("record") == "provenance"][0]
        # Each parent yields two 4-word windows ("same four words here",
        # "tail words"); both are identical across the parents, so both
        # dedupe: 4 derived rows, 2 units.
        self.assertEqual(prov["counts"], {"derived_rows": 4, "units": 2})
        shared = [u for u in units if u["text"] == dup]
        self.assertEqual(len(shared), 1)
        # Representative: min parent id (ta < tb).
        self.assertEqual(shared[0]["parent_id"], "t" + "a" * 15)
        self.assertEqual(shared[0]["id"], sha16(dup))


class VariantsLoud(unittest.TestCase):
    """Misuse fails loudly before any output is written — the thread's
    no-silent-shift discipline applied to variant derivation."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.parent = Path(self.tmp.name) / "parent.jsonl"
        self.out = Path(self.tmp.name) / "variant.jsonl"

    def run_variants(self, *extra):
        return run_cli(
            "variants", "--corpus", str(self.parent), "--out", str(self.out), *extra
        )

    def test_window_rejected_on_code_corpus(self):
        write_parent(self.parent, "code", [
            {"record": "unit", "id": "c" + "0" * 15, "workload": "code",
             "text": "fn a() {}", "file_path": "a.rs", "node_type": "function",
             "name": "a", "language": "rust", "start_line": 1, "end_line": 1},
        ])
        proc = self.run_variants("--window", "512")
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("text-workload", proc.stderr)
        self.assertFalse(self.out.exists())

    def test_strip_header_rejected_on_text_corpus(self):
        write_parent(self.parent, "text", [
            text_unit("t" + "0" * 15, "some words"),
        ])
        proc = self.run_variants("--strip-header")
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("code-workload", proc.stderr)
        self.assertFalse(self.out.exists())

    def test_window_and_strip_header_together_rejected(self):
        proc = self.run_variants("--window", "512", "--strip-header")
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("mutually exclusive", proc.stderr)

    def test_neither_transform_rejected(self):
        proc = self.run_variants()
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("exactly one", proc.stderr)

    def test_window_below_one_rejected(self):
        proc = self.run_variants("--window", "0")
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn(">= 1", proc.stderr)

    def test_wordless_parent_unit_rejected_with_unit_named(self):
        write_parent(self.parent, "text", [
            text_unit("t" + "1" * 15, "   \n\t "),
        ])
        proc = self.run_variants("--window", "512")
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("t" + "1" * 15, proc.stderr)
        self.assertFalse(self.out.exists())

    def test_parent_without_provenance_line_rejected(self):
        self.parent.write_text(
            json.dumps({"schema": "corpus/1", "items": []}) + "\n", encoding="utf-8"
        )
        proc = self.run_variants("--window", "512")
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("corpus-jsonl/1", proc.stderr)

    def test_missing_parent_rejected(self):
        proc = self.run_variants("--window", "512")
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("parent.jsonl", proc.stderr)


class VariantsStripHeader(unittest.TestCase):
    """The code arm: the plugin's metadata header stripped from chunk text.

    Header shape measured over both frozen corpora (915 code + 920 text
    units, all matching): line 1 '<Language> <type> ["<name>"]', line 2
    'in <path>', optional 'Purpose: ...' line, then a blank line before the
    body. The Purpose line is absent in 127 code / 10 text units."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.parent = Path(self.tmp.name) / "code.jsonl"
        self.out = Path(self.tmp.name) / "code-noheader.jsonl"

    def export(self):
        return run_cli(
            "variants", "--corpus", str(self.parent), "--out", str(self.out),
            "--strip-header",
        )

    def write_parent_units(self, units):
        write_parent(self.parent, "code", units)

    def code_unit(self, uid, text, **meta):
        unit = {
            "record": "unit", "id": uid, "workload": "code", "text": text,
            "file_path": "src/a.rs", "node_type": "function", "name": "a",
            "language": "rust", "start_line": 1, "end_line": 2,
        }
        unit.update(meta)
        return unit

    def test_three_line_header_stripped_with_header_preserved_in_record(self):
        text = (
            'Rust struct "Ping"\nin src/sensors/ping.rs\nPurpose: caching\n\n'
            "pub struct Ping { latency: u64 }"
        )
        header = 'Rust struct "Ping"\nin src/sensors/ping.rs\nPurpose: caching'
        body = "pub struct Ping { latency: u64 }"
        self.write_parent_units([self.code_unit(sha16(text), text)])
        proc = self.export()
        self.assertEqual(proc.returncode, 0, proc.stderr)
        lines = read_jsonl(self.out)
        units = [l for l in lines if l.get("record") == "unit"]
        self.assertEqual(len(units), 1)
        unit = units[0]
        self.assertEqual(unit["text"], body)
        self.assertEqual(unit["id"], sha16(body))
        # The stripped header is kept in the record — provenance, not
        # embedded text.
        self.assertEqual(unit["stripped_header"], header)
        self.assertEqual(unit["parent_id"], sha16(text))

    def test_two_line_header_without_purpose_stripped(self):
        text = 'Rust implementation "Theme"\nin src/config.rs\n\ngraph: rgba!(0xcc)'
        body = "graph: rgba!(0xcc)"
        self.write_parent_units([self.code_unit(sha16(text), text)])
        proc = self.export()
        self.assertEqual(proc.returncode, 0, proc.stderr)
        unit = [l for l in read_jsonl(self.out) if l.get("record") == "unit"][0]
        self.assertEqual(unit["text"], body)
        self.assertEqual(
            unit["stripped_header"],
            'Rust implementation "Theme"\nin src/config.rs',
        )

    def test_headerless_unit_passes_through(self):
        text = "print('hi')\nno header in this text"
        self.write_parent_units([self.code_unit(sha16(text), text, node_type=None, name=None)])
        proc = self.export()
        self.assertEqual(proc.returncode, 0, proc.stderr)
        unit = [l for l in read_jsonl(self.out) if l.get("record") == "unit"][0]
        self.assertEqual(unit["text"], text)
        self.assertIsNone(unit["stripped_header"])
        # Headerless body == parent text, so the derived id is the parent's.
        self.assertEqual(unit["id"], sha16(text))
        self.assertEqual(unit["parent_id"], sha16(text))

    def test_ambiguous_header_shape_rejected_with_unit_named(self):
        # Second line looks like the header's 'in <path>' but no blank line
        # follows — refusing to guess where the header ends.
        text = "looks like a header\nin somewhere.md\nbody straight after"
        self.write_parent_units([self.code_unit("c" + "3" * 15, text)])
        proc = self.export()
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("c" + "3" * 15, proc.stderr)
        self.assertFalse(self.out.exists())

    def test_counts_and_transform_in_provenance(self):
        text = 'Rust block\nin src/a.rs\nPurpose: x\n\nbody words'
        self.write_parent_units([
            self.code_unit(sha16(text), text),
            self.code_unit("c" + "4" * 15, "no header text", node_type=None, name=None),
        ])
        proc = self.export()
        self.assertEqual(proc.returncode, 0, proc.stderr)
        prov = [l for l in read_jsonl(self.out) if l.get("record") == "provenance"][0]
        self.assertEqual(prov["transform"], {"strip_header": True})
        self.assertEqual(prov["counts"], {"derived_rows": 2, "units": 2})
        self.assertEqual(prov["workload"], "code")


if __name__ == "__main__":
    unittest.main()
