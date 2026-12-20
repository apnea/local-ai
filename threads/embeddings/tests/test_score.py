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


class ScoreVariantMapping(unittest.TestCase):
    """Golden ids reference parent units; variant corpora (ticket 08) contain
    derived units with content-hash ids. The scorer resolves a missing id
    through the `parent_id` fields on derived units: golden parent order,
    window_index ascending within a parent. Every derived unit of a parent
    shares its parent's grade (tied grades for nDCG — a parent's windows are
    equally relevant).

    Worked example: query "alpha beta"; parents p1 ("alpha beta", "alpha
    gamma" windows) and p2 ("beta delta" window). Cosines: w(p1,0) 1.0;
    w(p1,1) and w(p2,0) tie at 0.5 — id order decides which ranks 2nd, and
    the two possible nDCG values (tied grading) are disjoint from the
    positional-grading values, so the assertion pins tied grades regardless
    of the hash tiebreak.
    """

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        assert cls.tmp  # silence linters on the addCleanup pattern below

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    @staticmethod
    def sha16(text):
        return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]

    @classmethod
    def write_corpus(cls, path, workload, units):
        prov = {"schema": "corpus-jsonl/1", "record": "provenance", "workload": workload}
        lines = [json.dumps(prov)] + [json.dumps(u) for u in units]
        path.write_text("".join(line + "\n" for line in lines), encoding="utf-8")

    @classmethod
    def derived_units(cls):
        """A hand-written window arm output for parents p1/p2/p3, plus a
        strip arm output for code parent c1. Parents p1-p3 texts:
        p1 = 'alpha beta' (split into two windows of the sweep's own shape),
        p2 = 'beta delta', p3 = 'zeta'."""
        def unit(uid_text, parent, workload, index, **extra):
            unit = {
                "record": "unit", "id": cls.sha16(uid_text), "workload": workload,
                "text": uid_text, "parent_id": parent,
                "file_path": "docs/a.md", "node_type": "block", "name": None,
                "language": "markdown", "start_line": 1, "end_line": 2,
            }
            if index is not None:
                unit["window_index"] = index
            unit.update(extra)
            return unit
        text = [
            unit("alpha beta", "p" + "1" * 15, "text", 0),
            unit("alpha gamma", "p" + "1" * 15, "text", 1),
            unit("beta delta", "p" + "2" * 15, "text", 0),
            unit("zeta", "p" + "3" * 15, "text", 0),
        ]
        code = [
            unit("fn body", "c" + "1" * 15, "code", None,
                 stripped_header="Rust fn\nin src/a.rs", file_path="src/a.rs",
                 node_type="function", name="a", language="rust"),
        ]
        return text, code

    @classmethod
    def golden_doc(cls):
        return {
            "schema": "golden/1",
            "ratified": False,
            "items": [
                {"id": "g-t", "workload": "text", "query": "alpha beta",
                 "relevant": ["p" + "1" * 15, "p" + "2" * 15]},
                {"id": "g-c", "workload": "code", "query": "fn body",
                 "relevant": ["c" + "1" * 15]},
                {"id": "g-e", "workload": "entity", "query": "alpha",
                 "relevant": ["p" + "1" * 15], "hard_negatives": ["p" + "2" * 15],
                 "held_out": True},
            ],
        }

    @classmethod
    def run_mapping_score(cls):
        text, code = cls.derived_units()
        text_path = Path(cls.tmp.name) / "text-w.jsonl"
        code_path = Path(cls.tmp.name) / "code-nh.jsonl"
        cls.write_corpus(text_path, "text", text)
        cls.write_corpus(code_path, "code", code)
        golden = Path(cls.tmp.name) / "golden.json"
        golden.write_text(json.dumps(cls.golden_doc()))
        proc = run_cli(
            "score", "--corpus", str(text_path), "--corpus", str(code_path),
            "--golden", str(golden), "--embedder", "stub",
        )
        return proc, golden

    def test_mapping_resolves_parents_and_records_the_expansion(self):
        proc, _ = self.run_mapping_score()
        self.assertEqual(proc.returncode, 0, proc.stderr)
        record = json.loads(proc.stdout)
        # Every golden ref was a parent id that needed expansion: 5 refs
        # (2 text + 1 code + 1 entity relevant + 1 entity negative) across
        # all 3 items.
        self.assertEqual(record["golden_mapping"], {
            "rule": "containment via parent_id",
            "items_mapped": 3,
            "refs_expanded": 5,
        })

    def test_window_expansion_keeps_parent_order_and_ties_grades(self):
        proc, _ = self.run_mapping_score()
        self.assertEqual(proc.returncode, 0, proc.stderr)
        text = json.loads(proc.stdout)["metrics"]["per_workload"]["text"]
        # w(p1,0) ranks 1st (cos 1.0); w(p1,1) and w(p2,0) tie at 0.5, id
        # order decides 2nd/3rd. Tied grades: nDCG is 1.0 when the p1 window
        # ranks 2nd, (2 + 1/log2(3) + 1) / (2 + 2/log2(3) + 1/2) otherwise.
        # Positional grading would give 0.790070/0.762529 — neither is
        # accepted here, whatever the hash order.
        tied = {
            1.0,
            round((2 + 1 / math.log2(3) + 1) / (2 + 2 / math.log2(3) + 0.5), 6),
        }
        self.assertIn(text["ndcg@10"], tied)
        self.assertEqual(text["hit@3"], 1.0)
        self.assertEqual(text["mrr"], 1.0)
        self.assertEqual(text["n"], 1)

    def test_entity_negatives_expand_and_separation_survives(self):
        proc, _ = self.run_mapping_score()
        self.assertEqual(proc.returncode, 0, proc.stderr)
        record = json.loads(proc.stdout)
        entity = record["metrics"]["per_workload"]["entity"]
        # Query "alpha": both p1 windows score 1/sqrt(2), the p2 negative 0.
        self.assertAlmostEqual(entity["separation"], 1 / math.sqrt(2), places=6)
        self.assertEqual(entity["mrr"], 1.0)
        # The held-out flag travels with the item, mapping untouched.
        self.assertEqual(record["metrics"]["held_out"]["n"], 1)
        self.assertEqual(record["metrics"]["held_out"]["mrr"], 1.0)

    def test_strip_arm_maps_one_to_one(self):
        proc, _ = self.run_mapping_score()
        self.assertEqual(proc.returncode, 0, proc.stderr)
        code = json.loads(proc.stdout)["metrics"]["per_workload"]["code"]
        self.assertEqual(code["n"], 1)
        self.assertEqual(code["mrr"], 1.0)
        self.assertEqual(code["ndcg@10"], 1.0)

    def test_parent_corpus_scoring_records_no_mapping_block(self):
        proc = run_cli("score")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertNotIn("golden_mapping", json.loads(proc.stdout))

    def test_unresolvable_id_over_derived_corpus_fails_loudly(self):
        text, code = self.derived_units()
        text_path = Path(self.tmp.name) / "text-w.jsonl"
        code_path = Path(self.tmp.name) / "code-nh.jsonl"
        self.write_corpus(text_path, "text", text)
        self.write_corpus(code_path, "code", code)
        golden = Path(self.tmp.name) / "bad.json"
        doc = self.golden_doc()
        doc["items"][0]["relevant"] = ["ghost-id"]
        golden.write_text(json.dumps(doc))
        proc = run_cli(
            "score", "--corpus", str(text_path), "--corpus", str(code_path),
            "--golden", str(golden), "--embedder", "stub",
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("ghost-id", proc.stderr)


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
