"""External tests for the measure script's `score` seam.

Per the thread spec (GitHub issue #2, Testing Decisions): tests exercise the
measure script CLI externally with the stub embedder — deterministic vectors
in, expected metrics out. The test path contains no ollama, no VRAM, no
network.

Run: python3 -m unittest discover -s threads/embeddings/tests
"""

import hashlib
import json
import math
import subprocess
import tempfile
import unittest
from pathlib import Path

THREAD = Path(__file__).resolve().parent.parent
SCRIPT = THREAD / "measure-embeddings.py"
CORPUS = THREAD / "fixtures" / "corpus-fixture.json"
GOLDEN = THREAD / "fixtures" / "golden-fixture.json"

METRIC_KEYS = ("n", "hit@3", "hit@5", "mrr", "ndcg@10")


def run_cli(*args):
    return subprocess.run(
        ["python3", str(SCRIPT), *args], capture_output=True, text=True
    )


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class ScoreRecord(unittest.TestCase):
    def test_score_on_bundled_fixtures_emits_results_record(self):
        proc = run_cli("score")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        record = json.loads(proc.stdout)
        self.assertEqual(record["schema"], "results/1")
        self.assertEqual(record["embedder"]["name"], "stub")
        self.assertGreater(record["embedder"]["dims"], 0)
        # Provenance is content-addressed, not just path-addressed.
        self.assertEqual(record["corpus"]["sha256s"], [sha256(CORPUS)])
        self.assertEqual(record["golden"]["sha256"], sha256(GOLDEN))
        self.assertFalse(record["golden"]["ratified"])
        metrics = record["metrics"]
        for block in ("per_workload", "held_out"):
            self.assertIn(block, metrics)
        self.assertNotIn("blended", metrics)
        self.assertEqual(
            sorted(metrics["per_workload"]), ["code", "entity", "text"]
        )
        for block in list(metrics["per_workload"].values()) + [
            metrics["held_out"],
        ]:
            for key in METRIC_KEYS:
                self.assertIn(key, block)
        self.assertIn("separation", metrics["per_workload"]["entity"])
        # Provenance paths are repo-relative so records stay portable.
        self.assertEqual(
            record["corpus"]["paths"],
            ["threads/embeddings/fixtures/corpus-fixture.json"],
        )


class ScoreMetrics(unittest.TestCase):
    """Worked example: metric values computed by hand from the fixture texts.

    The stub embedder is a normalized unigram bag-of-words, so cosine is
    token overlap. Hand-derived expectations: in the text workload, g1 and
    g2 rank their gold first while g3 ("starter schedule notes") is beaten
    by fx-t4 (3/3 query tokens shared vs fx-t2's 2/3), so text MRR is
    (1+1+0.5)/3 and text nDCG@10 is (1+1+1/log2(3))/3. Entity g5 scores
    cos = 2/sqrt(2*4) = 0.7071 against its positive and 0 against its
    disjoint hard negative, so separation is 0.7071.
    """

    @classmethod
    def setUpClass(cls):
        proc = run_cli("score")
        cls.proc = proc
        assert proc.returncode == 0, proc.stderr
        cls.record = json.loads(proc.stdout)

    def test_text_workload_partial_credit(self):
        text = self.record["metrics"]["per_workload"]["text"]
        self.assertEqual(text["n"], 3)
        self.assertEqual(text["hit@3"], 1.0)
        self.assertEqual(text["hit@5"], 1.0)
        self.assertAlmostEqual(text["mrr"], 5 / 6, places=6)
        self.assertAlmostEqual(text["ndcg@10"], (2 + 1 / math.log2(3)) / 3, places=6)
        self.assertNotIn("separation", text)

    def test_code_workload_perfect(self):
        code = self.record["metrics"]["per_workload"]["code"]
        self.assertEqual(code["n"], 1)
        self.assertEqual(code["hit@3"], 1.0)
        self.assertEqual(code["mrr"], 1.0)
        self.assertEqual(code["ndcg@10"], 1.0)

    def test_entity_separation(self):
        entity = self.record["metrics"]["per_workload"]["entity"]
        self.assertEqual(entity["n"], 1)
        self.assertEqual(entity["mrr"], 1.0)
        self.assertAlmostEqual(entity["separation"], 2 / math.sqrt(8), places=6)

    def test_held_out_subset(self):
        held = self.record["metrics"]["held_out"]
        self.assertEqual(held["n"], 1)
        self.assertEqual(held["mrr"], 1.0)


class ScoreOutFile(unittest.TestCase):
    def test_out_writes_same_record_to_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "record.json"
            proc = run_cli("score", "--out", str(out))
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(json.loads(out.read_text()), json.loads(proc.stdout))


class UnimplementedSubcommands(unittest.TestCase):
    def test_unimplemented_subcommands_exit_2_with_note(self):
        # corpus is implemented (tests/test_corpus.py); time/report still stubs.
        for name in ("time", "report"):
            with self.subTest(command=name):
                proc = run_cli(name)
                self.assertEqual(proc.returncode, 2)
                self.assertIn("not implemented", proc.stderr)
                self.assertEqual(proc.stdout, "")


class GoldenValidation(unittest.TestCase):
    def test_unknown_corpus_id_fails_loudly(self):
        with tempfile.TemporaryDirectory() as tmp:
            golden = Path(tmp) / "bad-golden.json"
            golden.write_text(json.dumps({
                "schema": "golden/1",
                "ratified": False,
                "items": [{
                    "id": "gx", "workload": "text", "query": "anything",
                    "relevant": ["no-such-id"],
                }],
            }))
            proc = run_cli("score", "--golden", str(golden))
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("no-such-id", proc.stderr)

    def test_missing_ratification_state_fails_loudly(self):
        # Issue #5: ratification state must be explicit, never implied.
        with tempfile.TemporaryDirectory() as tmp:
            golden = Path(tmp) / "no-ratification.json"
            golden.write_text(json.dumps({
                "schema": "golden/1",
                "items": [{
                    "id": "gx", "workload": "text", "query": "anything",
                    "relevant": ["fx-t1"],
                }],
            }))
            proc = run_cli("score", "--golden", str(golden))
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("ratified", proc.stderr)

    def test_non_bool_ratification_fails_loudly(self):
        with tempfile.TemporaryDirectory() as tmp:
            golden = Path(tmp) / "bad-ratification.json"
            golden.write_text(json.dumps({
                "schema": "golden/1",
                "ratified": "yes",
                "items": [{
                    "id": "gx", "workload": "text", "query": "anything",
                    "relevant": ["fx-t1"],
                }],
            }))
            proc = run_cli("score", "--golden", str(golden))
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("ratified", proc.stderr)

    def test_non_bool_held_out_fails_loudly(self):
        with tempfile.TemporaryDirectory() as tmp:
            golden = Path(tmp) / "bad-held-out.json"
            golden.write_text(json.dumps({
                "schema": "golden/1",
                "ratified": False,
                "items": [{
                    "id": "gx", "workload": "text", "query": "anything",
                    "relevant": ["fx-t1"], "held_out": "yes",
                }],
            }))
            proc = run_cli("score", "--golden", str(golden))
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("held_out", proc.stderr)


class CorpusFormats(unittest.TestCase):
    """Ticket #5: golden ids must resolve against the *exported* corpora —
    corpus-jsonl/1 files, possibly more than one (code + text)."""

    @staticmethod
    def fixture_items():
        doc = json.loads(CORPUS.read_text())
        return doc["items"]

    _default_metrics = None  # cached: one default `score` run per suite

    @classmethod
    def default_metrics(cls):
        if cls._default_metrics is None:
            proc = run_cli("score")
            assert proc.returncode == 0, proc.stderr
            cls._default_metrics = json.loads(proc.stdout)["metrics"]
        return cls._default_metrics

    def test_score_accepts_exported_jsonl_corpus(self):
        with tempfile.TemporaryDirectory() as tmp:
            jsonl = Path(tmp) / "corpus.jsonl"
            lines = [{"schema": "corpus-jsonl/1", "record": "provenance", "workload": "mixed"}]
            lines += [{"record": "unit", **item} for item in self.fixture_items()]
            jsonl.write_text("".join(json.dumps(line) + "\n" for line in lines))
            proc = run_cli("score", "--corpus", str(jsonl))
            self.assertEqual(proc.returncode, 0, proc.stderr)
            record = json.loads(proc.stdout)
            self.assertEqual(record["metrics"], self.default_metrics())
            self.assertEqual(record["corpus"]["sha256s"], [sha256(jsonl)])

    def test_score_accepts_multiple_corpus_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            code = Path(tmp) / "code.json"
            text = Path(tmp) / "text.json"
            by_wl = {"code": [], "other": []}
            for item in self.fixture_items():
                by_wl["code" if item["workload"] == "code" else "other"].append(item)
            for path, wl in ((code, "code"), (text, "other")):
                path.write_text(json.dumps({"schema": "corpus/1", "workload": wl, "items": by_wl[wl]}))
            proc = run_cli("score", "--corpus", str(code), "--corpus", str(text))
            self.assertEqual(proc.returncode, 0, proc.stderr)
            record = json.loads(proc.stdout)
            self.assertEqual(record["metrics"], self.default_metrics())
            self.assertEqual(
                record["corpus"]["paths"],
                [str(code), str(text)],
            )

    def test_duplicate_corpus_id_across_files_fails_loudly(self):
        with tempfile.TemporaryDirectory() as tmp:
            items = self.fixture_items()
            first = Path(tmp) / "first.json"
            second = Path(tmp) / "second.json"
            first.write_text(json.dumps({"schema": "corpus/1", "items": items[:3]}))
            second.write_text(json.dumps({"schema": "corpus/1", "items": items[2:5]}))
            proc = run_cli("score", "--corpus", str(first), "--corpus", str(second))
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("duplicate", proc.stderr)
            self.assertIn(items[2]["id"], proc.stderr)

    def test_jsonl_unknown_record_type_fails_loudly(self):
        with tempfile.TemporaryDirectory() as tmp:
            jsonl = Path(tmp) / "corpus.jsonl"
            items = self.fixture_items()
            lines = [{"schema": "corpus-jsonl/1", "record": "provenance"}]
            lines += [{"record": "unit", **items[0]}, {"record": "widget", "id": "x"}]
            jsonl.write_text("".join(json.dumps(line) + "\n" for line in lines))
            proc = run_cli("score", "--corpus", str(jsonl))
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("widget", proc.stderr)

    def test_entity_items_rank_over_text_units_without_entity_stamps(self):
        # Real corpora stamp only text/code workloads; entity golden items
        # reference text-corpus units by design. Entity metrics must come out
        # of that pool — not be structurally zero (ticket 03 review).
        with tempfile.TemporaryDirectory() as tmp:
            corpus = Path(tmp) / "corpus.json"
            corpus.write_text(json.dumps({"schema": "corpus/1", "items": [
                {"id": "tx1", "workload": "text",
                 "text": "Alice Paget, principal flautist"},
                {"id": "tx2", "workload": "text",
                 "text": "Sourdough starter fermentation schedule"},
                {"id": "cd1", "workload": "code",
                 "text": "fn retry_with_backoff(attempts: u32)"},
            ]}))
            golden = Path(tmp) / "golden.json"
            golden.write_text(json.dumps({
                "schema": "golden/1", "ratified": False,
                "items": [{
                    "id": "e1", "workload": "entity", "query": "alice paget",
                    "relevant": ["tx1"], "hard_negatives": ["tx2"],
                }],
            }))
            proc = run_cli("score", "--corpus", str(corpus), "--golden", str(golden))
            self.assertEqual(proc.returncode, 0, proc.stderr)
            entity = json.loads(proc.stdout)["metrics"]["per_workload"]["entity"]
            self.assertEqual(entity["n"], 1)
            self.assertEqual(entity["hit@3"], 1.0)
            self.assertEqual(entity["mrr"], 1.0)
            self.assertGreater(entity["separation"], 0)

    def test_golden_workload_without_corpus_units_fails_loudly(self):
        with tempfile.TemporaryDirectory() as tmp:
            corpus = Path(tmp) / "corpus.json"
            corpus.write_text(json.dumps({"schema": "corpus/1", "items": [
                {"id": "cd1", "workload": "code", "text": "fn retry()"},
            ]}))
            golden = Path(tmp) / "golden.json"
            golden.write_text(json.dumps({
                "schema": "golden/1", "ratified": False,
                "items": [{
                    "id": "t1", "workload": "text", "query": "retry",
                    "relevant": ["cd1"],
                }],
            }))
            proc = run_cli("score", "--corpus", str(corpus), "--golden", str(golden))
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("text", proc.stderr)
            self.assertIn("no corpus units", proc.stderr)


if __name__ == "__main__":
    unittest.main()
