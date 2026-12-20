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
        self.assertEqual(record["corpus"]["sha256"], sha256(CORPUS))
        self.assertEqual(record["golden"]["sha256"], sha256(GOLDEN))
        self.assertFalse(record["golden"]["ratified"])
        metrics = record["metrics"]
        for block in ("per_workload", "blended", "held_out"):
            self.assertIn(block, metrics)
        self.assertEqual(
            sorted(metrics["per_workload"]), ["code", "entity", "text"]
        )
        for block in list(metrics["per_workload"].values()) + [
            metrics["blended"],
            metrics["held_out"],
        ]:
            for key in METRIC_KEYS:
                self.assertIn(key, block)
        self.assertIn("separation", metrics["per_workload"]["entity"])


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

    def test_blended_and_held_out(self):
        metrics = self.record["metrics"]
        self.assertEqual(metrics["blended"]["n"], 5)
        self.assertAlmostEqual(metrics["blended"]["mrr"], 0.9, places=6)
        self.assertAlmostEqual(
            metrics["blended"]["ndcg@10"], (4 + 1 / math.log2(3)) / 5, places=6
        )
        held = metrics["held_out"]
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
        for name in ("corpus", "time", "report"):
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


if __name__ == "__main__":
    unittest.main()

