"""Tests for the golden review sheet generator (ticket 05 scaffold, issue #7).

The sheet renders the agent-drafted golden set for the operator's
ratification pass. Tests drive the generator as a subprocess against the
real frozen corpora and a fixture golden set — no ollama, no VRAM, no
network.

Run: python3 -m unittest discover -s threads/embeddings/tests
"""

import hashlib
import json
import subprocess
import tempfile
import unittest
from pathlib import Path

THREAD = Path(__file__).resolve().parent.parent
SCRIPT = THREAD / "make-review-sheet.py"
GOLDEN = THREAD / "golden" / "golden-v1.json"
CORPORA = [THREAD / "corpora" / "code.jsonl", THREAD / "corpora" / "text.jsonl"]


def run_cli(*args):
    return subprocess.run(
        ["python3", str(SCRIPT), *args], capture_output=True, text=True
    )


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class RenderedRealSet(unittest.TestCase):
    """The committed sheet must correspond to the committed golden set."""

    @classmethod
    def setUpClass(cls):
        cls.proc = run_cli("--out", str(THREAD / "golden" / "review-sheet.md"))
        cls.sheet = (
            THREAD / "golden" / "review-sheet.md"
        ).read_text()
        cls.golden_doc = json.loads(GOLDEN.read_text())

    def test_generation_succeeds_on_frozen_corpora(self):
        self.assertEqual(self.proc.returncode, 0, self.proc.stderr)

    def test_every_golden_item_has_a_section(self):
        for item in self.golden_doc["items"]:
            with self.subTest(item=item["id"]):
                self.assertIn(f"### {item['id']}", self.sheet)

    def test_carries_ratification_state_and_counts(self):
        # The sheet reports whatever the golden file says — the flag moves,
        # the invariant is that sheet and file agree.
        self.assertIn(
            f"`ratified: {str(self.golden_doc['ratified']).lower()}`", self.sheet
        )
        corpus_units = sum(len(p.read_text().splitlines()) - 1 for p in CORPORA)
        self.assertIn(f"({corpus_units} units)", self.sheet)
        held_out = sum(1 for i in self.golden_doc["items"] if i.get("held_out"))
        self.assertEqual(self.sheet.count("**HELD-OUT**"), held_out)

    def test_queries_and_relevant_texts_are_presented(self):
        first = self.golden_doc["items"][0]
        self.assertIn(f"**Query:** {first['query']}", self.sheet)
        for cid in first["relevant"]:
            self.assertIn(f"`{cid}`", self.sheet)

    def test_stub_hints_are_labelled_as_hints(self):
        self.assertIn("Stub hint:", self.sheet)
        self.assertIn("a review aid, never evidence", self.sheet)

    def test_rerender_is_byte_identical(self):
        with tempfile.TemporaryDirectory() as tmp:
            again = Path(tmp) / "sheet.md"
            proc = run_cli("--out", str(again))
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(
                sha256(again), sha256(THREAD / "golden" / "review-sheet.md")
            )


class LoudFailures(unittest.TestCase):
    """An unresolved golden id must stop the render, not leave a hole."""

    def test_unknown_corpus_id_fails_loudly(self):
        with tempfile.TemporaryDirectory() as tmp:
            corpus = Path(tmp) / "corpus.json"
            corpus.write_text(json.dumps({"schema": "corpus/1", "items": [
                {"id": "tx1", "workload": "text", "text": "some text"},
            ]}))
            golden = Path(tmp) / "golden.json"
            golden.write_text(json.dumps({
                "schema": "golden/1", "ratified": False,
                "items": [{
                    "id": "t1", "workload": "text", "query": "some text",
                    "relevant": ["no-such-id"],
                }],
            }))
            proc = run_cli("--corpus", str(corpus), "--golden", str(golden),
                           "--out", str(Path(tmp) / "sheet.md"))
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("no-such-id", proc.stderr)


if __name__ == "__main__":
    unittest.main()
