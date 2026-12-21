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
        # Every record self-identifies the script version that produced it.
        self.assertEqual(record["script"]["path"], "threads/embeddings/measure-embeddings.py")
        self.assertEqual(record["script"]["sha256"], sha256(SCRIPT))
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


class ScoreDump(unittest.TestCase):
    """score --dump: persist native-width vectors (schema vectors/1, JSONL:
    provenance line, then one line per corpus id and per golden query) so a
    later pass re-scores the same vectors with no re-embedding (operator
    decision 2026-12-21, tickets 08/09). CLI-driven, stub embedder, no
    ollama."""

    def dump_rows(self, dump_path):
        lines = [
            json.loads(line)
            for line in dump_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        return lines[0], lines[1:]

    @staticmethod
    def l2(vector):
        return math.sqrt(sum(v * v for v in vector))

    def test_dump_writes_provenance_and_all_vectors(self):
        with tempfile.TemporaryDirectory() as tmp:
            dump = Path(tmp) / "vectors.jsonl"
            proc = run_cli("score", "--dump", str(dump))
            self.assertEqual(proc.returncode, 0, proc.stderr)
            provenance, rows = self.dump_rows(dump)
            self.assertEqual(provenance["schema"], "vectors/1")
            self.assertEqual(provenance["record"], "provenance")
            self.assertEqual(provenance["embedder"]["name"], "stub")
            self.assertGreater(provenance["embedder"]["dims"], 0)
            self.assertEqual(provenance["corpus"]["sha256s"], [sha256(CORPUS)])
            self.assertEqual(provenance["golden"]["sha256"], sha256(GOLDEN))
            for row in rows:
                self.assertEqual(row["record"], "vector")
                self.assertIn(row["role"], ("corpus", "query"))
                self.assertIsInstance(row["vector"], list)
                self.assertTrue(row["vector"])
                self.assertTrue(all(isinstance(v, (int, float)) for v in row["vector"]))
                self.assertEqual(len(row["vector"]), provenance["embedder"]["dims"])
            corpus_ids = {
                item["id"] for item in json.loads(CORPUS.read_text())["items"]
            }
            golden_ids = [
                item["id"] for item in json.loads(GOLDEN.read_text())["items"]
            ]
            corpus_rows = [r for r in rows if r["role"] == "corpus"]
            query_rows = [r for r in rows if r["role"] == "query"]
            self.assertEqual({r["id"] for r in corpus_rows}, corpus_ids)
            # One vector per corpus id (pool duplication collapses) and one
            # query-role vector per golden item, in golden file order.
            self.assertEqual(len(corpus_rows), len(corpus_ids))
            self.assertEqual([r["id"] for r in query_rows], golden_ids)
            for row in rows:
                self.assertAlmostEqual(self.l2(row["vector"]), 1.0, places=9)

    def test_dump_is_byte_identical_on_rerun(self):
        with tempfile.TemporaryDirectory() as tmp:
            first = Path(tmp) / "first.jsonl"
            second = Path(tmp) / "second.jsonl"
            self.assertEqual(run_cli("score", "--dump", str(first)).returncode, 0)
            self.assertEqual(run_cli("score", "--dump", str(second)).returncode, 0)
            self.assertEqual(first.read_bytes(), second.read_bytes())

    def test_dump_does_not_change_metrics(self):
        with tempfile.TemporaryDirectory() as tmp:
            dump = Path(tmp) / "vectors.jsonl"
            plain = run_cli("score")
            dumped = run_cli("score", "--dump", str(dump))
            self.assertEqual(plain.returncode, 0, plain.stderr)
            self.assertEqual(dumped.returncode, 0, dumped.stderr)
            self.assertEqual(
                json.loads(plain.stdout), json.loads(dumped.stdout)
            )

    def test_dump_refuses_truncation(self):
        # Dumps must stay native-width: truncation belongs to re-scoring a
        # dump (ticket 09); a truncated dump could never be re-widened.
        with tempfile.TemporaryDirectory() as tmp:
            dump = Path(tmp) / "vectors.jsonl"
            proc = run_cli(
                "score", "--dump", str(dump), "--truncate-dims", "4"
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("--dump", proc.stderr)
            self.assertFalse(dump.exists())


class UnimplementedSubcommands(unittest.TestCase):
    def test_all_subcommands_are_implemented(self):
        # corpus (tests/test_corpus.py), time (tests/test_time.py) and
        # report (tests/test_report.py) are all implemented now.
        help_text = run_cli("--help").stdout
        for name in ("score", "corpus", "variants", "time", "report"):
            self.assertIn(name, help_text)


class ScoreVariantMapping(unittest.TestCase):
    """Golden ids reference parent units; variant corpora (ticket 08) contain
    derived units with content-hash ids. The scorer resolves a missing id
    through the `parent_id` fields on derived units: golden parent order,
    window_index ascending within a parent. Every derived unit of a parent
    shares its parent's grade (tied grades for nDCG — a parent's windows are
    equally relevant).

    Worked example, deterministic (no cosine ties): query "alpha beta".
    Cosines: w(p1,0)="alpha beta" 1.0, w(p2,0)="beta delta" 0.5,
    w(p1,1)="alpha gamma delta" 1/sqrt(6), distractor 0 — the ranking is
    fixed, so tied grading gives nDCG
    (2 + 1/log2(3) + 1) / (2 + 2/log2(3) + 1/2) = 0.965195 while positional
    grading over the expanded list [3,2,1] gives 0.972504: the assertion
    rejects a tied-grades regression whatever the corpus ids hash to.
    """

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    @staticmethod
    def sha16(text):
        return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]

    def write_corpus(self, path, workload, units):
        prov = {"schema": "corpus-jsonl/1", "record": "provenance", "workload": workload}
        lines = [json.dumps(prov)] + [json.dumps(u) for u in units]
        path.write_text("".join(line + "\n" for line in lines), encoding="utf-8")

    def derived_units(self):
        """A hand-written window arm output for parents p1/p2/p3, plus a
        strip arm output for code parent c1. Parents p1-p3 texts:
        p1 = 'alpha beta' (split into two windows of the sweep's own shape),
        p2 = 'beta delta', p3 = 'zeta'."""
        def unit(uid_text, parent, workload, index, **extra):
            unit = {
                "record": "unit", "id": self.sha16(uid_text), "workload": workload,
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
            unit("alpha gamma delta", "p" + "1" * 15, "text", 1),
            unit("beta delta", "p" + "2" * 15, "text", 0),
            unit("zeta", "p" + "3" * 15, "text", 0),
        ]
        code = [
            unit("fn body", "c" + "1" * 15, "code", None,
                 stripped_header="Rust fn\nin src/a.rs", file_path="src/a.rs",
                 node_type="function", name="a", language="rust"),
        ]
        return text, code

    def golden_doc(self):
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

    def run_mapping_score(self, golden_doc=None):
        text, code = self.derived_units()
        text_path = Path(self.tmp.name) / "text-w.jsonl"
        code_path = Path(self.tmp.name) / "code-nh.jsonl"
        self.write_corpus(text_path, "text", text)
        self.write_corpus(code_path, "code", code)
        golden = Path(self.tmp.name) / "golden.json"
        golden.write_text(json.dumps(golden_doc or self.golden_doc()))
        return run_cli(
            "score", "--corpus", str(text_path), "--corpus", str(code_path),
            "--golden", str(golden), "--embedder", "stub",
        )

    def test_mapping_resolves_parents_and_records_the_expansion(self):
        proc = self.run_mapping_score()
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
        proc = self.run_mapping_score()
        self.assertEqual(proc.returncode, 0, proc.stderr)
        text = json.loads(proc.stdout)["metrics"]["per_workload"]["text"]
        # Fixed ranking w(p1,0), w(p2,0), w(p1,1): tied grades
        # (p1's windows both grade 2) give 0.965195; positional grading over
        # the expanded list [3,2,1] would give 0.972504 — the assertion
        # fails under a tied-grades regression, with no hash tiebreak in
        # play.
        self.assertAlmostEqual(
            text["ndcg@10"],
            (2 + 1 / math.log2(3) + 1) / (2 + 2 / math.log2(3) + 0.5),
            places=6,
        )
        self.assertEqual(text["hit@3"], 1.0)
        self.assertEqual(text["mrr"], 1.0)
        self.assertEqual(text["n"], 1)

    def test_entity_negatives_expand_and_separation_survives(self):
        proc = self.run_mapping_score()
        self.assertEqual(proc.returncode, 0, proc.stderr)
        record = json.loads(proc.stdout)
        entity = record["metrics"]["per_workload"]["entity"]
        # Query "alpha" (single token, norm 1): w(p1,0) scores 1/sqrt(2),
        # w(p1,1) 1/sqrt(3), the p2 negative 0 — mean positive minus mean
        # negative.
        self.assertAlmostEqual(
            entity["separation"], (1 / math.sqrt(2) + 1 / math.sqrt(3)) / 2, places=6
        )
        self.assertEqual(entity["mrr"], 1.0)
        # The held-out flag travels with the item, mapping untouched.
        self.assertEqual(record["metrics"]["held_out"]["n"], 1)
        self.assertEqual(record["metrics"]["held_out"]["mrr"], 1.0)

    def test_strip_arm_maps_one_to_one(self):
        proc = self.run_mapping_score()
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
        doc = self.golden_doc()
        doc["items"][0]["relevant"] = ["ghost-id"]
        proc = self.run_mapping_score(golden_doc=doc)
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
                key = "code" if item["workload"] == "code" else "other"
                by_wl[key].append(item)
            for path, wl in ((code, "code"), (text, "other")):
                path.write_text(json.dumps(
                    {"schema": "corpus/1", "workload": wl, "items": by_wl[wl]}))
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
