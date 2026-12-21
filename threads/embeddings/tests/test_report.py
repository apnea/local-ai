"""External tests for the measure script's `report` seam (ticket 10, #12).

The report subcommand scans run dirs (results/1 + timing/1 records) and
renders the per-workload Pareto table: quality metrics vs bulk throughput
and latency, marking Pareto-dominated configs. Tests feed synthetic run
dirs — no ollama, no VRAM, no network.

Run: python3 -m unittest discover -s threads/embeddings/tests
"""

import json
import subprocess
import tempfile
import unittest
from pathlib import Path

THREAD = Path(__file__).resolve().parent.parent
SCRIPT = THREAD / "measure-embeddings.py"


def run_cli(*args):
    return subprocess.run(
        ["python3", str(SCRIPT), *args], capture_output=True, text=True
    )


def results_record(label, model, dims, per_workload, corpus_paths=("corpora/text.jsonl",)):
    return {
        "schema": "results/1",
        "embedder": {
            "name": label,
            "params": {"model": model, "base_url": "http://x/v1", "dims": dims,
                       "query_prefix": None, "truncate": None},
            "dims": dims,
        },
        "corpus": {"paths": list(corpus_paths), "sha256s": ["a" * 16] * len(corpus_paths)},
        "golden": {"path": "threads/embeddings/golden/golden-v1.json",
                   "sha256": "b" * 16, "ratified": True},
        "metrics": {"per_workload": per_workload},
    }


def timing_summary(label, bulk, latency):
    return {
        "schema": "timing/1",
        "record": "timing-summary",
        "embedder": {"name": label, "params": {}, "dims": 768},
        "corpus": {"path": "corpora/text.jsonl", "sha256": "c" * 16,
                   "units": 920, "sampled": 920, "stride": 1},
        "config": {},
        "bulk": [
            {"file": f"bulk-c{c}-r{r}.json", "concurrency": c, "run": r,
             "texts_per_s": v, "tokens_per_s": None, "wall_s": 1.0,
             "peak_vram_mib": None, "peak_ram_used_mib": 1}
            for (c, r, v) in bulk
        ],
        "latency": [
            {"file": f"latency-c{c}.json", "concurrency": c, "samples": 48,
             "p50_ms": p50, "p95_ms": p50 * 2, "peak_vram_mib": None}
            for (c, p50) in latency
        ],
    }


def quality(hit3, hit5, mrr, ndcg, separation=None):
    block = {"n": 10, "hit@3": hit3, "hit@5": hit5, "mrr": mrr, "ndcg@10": ndcg}
    if separation is not None:
        block["separation"] = separation
    return block


class ReportFixture(unittest.TestCase):
    """Four configs over the text workload, identical corpus set: A strictly
    dominated by B (worse on every axis including speed); C best quality but
    no timing record — unmarkable (a row can only be dominated by another
    row that reports every axis it reports); D edges B on mrr but is
    slower — dominated by nobody."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        runs = Path(cls.tmp.name) / "runs"
        for name, record in (
            ("20261221T000000Z-A", results_record(
                "A", "model-a", 768,
                {"text": quality(0.5, 0.6, 0.5, 0.5)})),
            ("20261221T000100Z-B", results_record(
                "B", "model-b", 768,
                {"text": quality(0.7, 0.8, 0.7, 0.7)})),
            ("20261221T000200Z-C", results_record(
                "C", "model-c", 1024,
                {"text": quality(0.9, 0.9, 0.9, 0.9)})),
            ("20261221T000300Z-D", results_record(
                "D", "model-d", 768,
                {"text": quality(0.7, 0.8, 0.75, 0.7)})),
        ):
            d = runs / name
            d.mkdir(parents=True)
            (d / "results.json").write_text(json.dumps(record))
            if name.endswith("-A"):
                (d / "timing.json").write_text(json.dumps(timing_summary(
                    "A",
                    bulk=[(16, 1, 90.0), (16, 2, 110.0), (32, 1, 100.0),
                          (32, 2, 100.0)],
                    latency=[(1, 30.0), (4, 35.0), (8, 45.0)],
                )))
            if name.endswith("-B") or name.endswith("-D"):
                speed = ((100.0, 120.0, 150.0, 170.0) if name.endswith("-B")
                         else (120.0, 140.0, 130.0))
                (d / "timing.json").write_text(json.dumps(timing_summary(
                    name.split("-", 1)[1],
                    bulk=[(16, 1, speed[0]), (16, 2, speed[1]), (32, 1, speed[2])]
                         + ([(32, 2, speed[3])] if len(speed) > 3 else []),
                    latency=[(1, 20.0 if name.endswith("-B") else 24.0),
                             (4, 25.0), (8, 40.0)],
                )))
        cls.runs = runs
        cls.proc = run_cli("report", "--runs", str(runs))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_renders_markdown_tables(self):
        self.assertEqual(self.proc.returncode, 0, self.proc.stderr)
        out = self.proc.stdout
        self.assertIn("# embeddings Pareto report", out)
        self.assertIn("## text", out)
        for label in ("A", "B", "C", "D"):
            self.assertIn(f"| {label} ", out)

    def test_speed_columns_joined_by_label(self):
        text = self.proc.stdout
        # B: median bulk c32 of (150, 170) = 160.0; p50 at c1 = 20.0.
        b_row = next(l for l in text.splitlines() if l.startswith("| B "))
        self.assertIn("160.0", b_row)
        self.assertIn("20.0", b_row)
        # A has a timing record too: c32 median 100.0, p50 30.0.
        a_row = next(l for l in text.splitlines() if l.startswith("| A "))
        self.assertIn("100.0", a_row)
        self.assertIn("30.0", a_row)
        # C has none: speed cells stay "-".
        c_row = next(l for l in text.splitlines() if l.startswith("| C "))
        self.assertIn("| - ", c_row)

    def test_dominated_marking(self):
        text = self.proc.stdout
        a_row = next(l for l in text.splitlines() if l.startswith("| A "))
        self.assertIn("yes", a_row)
        for label in ("B", "C", "D"):
            row = next(l for l in text.splitlines() if l.startswith(f"| {label} "))
            self.assertNotIn("yes", row)

    def test_quality_leader_without_timing_is_not_dominated(self):
        # C wins every quality metric but reports no speed: no row covers
        # all of C's axes, so C cannot be marked dominated.
        c_row = next(l for l in self.proc.stdout.splitlines()
                     if l.startswith("| C "))
        self.assertNotIn("yes", c_row)

    def test_reruns_are_byte_identical(self):
        again = run_cli("report", "--runs", str(self.runs))
        self.assertEqual(again.returncode, 0, again.stderr)
        self.assertEqual(again.stdout, self.proc.stdout)


class ReportEntitySeparation(unittest.TestCase):
    def test_separation_column_when_present(self):
        with tempfile.TemporaryDirectory() as tmp:
            runs = Path(tmp) / "runs"
            d = runs / "20261221T000000Z-E2"
            d.mkdir(parents=True)
            (d / "results.json").write_text(json.dumps(results_record(
                "E2", "qwen3", 1024,
                {"entity": quality(0.8, 0.8, 0.6, 0.7, separation=0.254)})))
            proc = run_cli("report", "--runs", str(runs))
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("separation", proc.stdout)
            self.assertIn("0.254", proc.stdout)


class ReportTimingJoin(unittest.TestCase):
    def test_timing_only_dir_joins_by_label(self):
        # Ticket 07's timing lives in its own `-time` dirs (no results.json);
        # the row joins by config label.
        with tempfile.TemporaryDirectory() as tmp:
            runs = Path(tmp) / "runs"
            results_dir = runs / "20261221T000000Z-E0"
            results_dir.mkdir(parents=True)
            (results_dir / "results.json").write_text(json.dumps(
                results_record("E0", "nomic", 768,
                               {"text": quality(0.9, 0.9, 0.8, 0.8)})))
            time_dir = runs / "20261221T000100Z-E0-time"
            time_dir.mkdir()
            (time_dir / "timing.json").write_text(json.dumps(timing_summary(
                "E0", bulk=[(16, 1, 20.0), (32, 1, 24.0)],
                latency=[(1, 33.0)])))
            proc = run_cli("report", "--runs", str(runs))
            self.assertEqual(proc.returncode, 0, proc.stderr)
            row = next(l for l in proc.stdout.splitlines()
                       if l.startswith("| E0 "))
            self.assertIn("24.0", row)
            self.assertIn("33.0", row)

    def test_corpus_group_is_order_insensitive(self):
        # Same two corpus files recorded in opposite CLI order (bake-off
        # code+text vs sweep text+code) are one dominance group: B dominates
        # A on quality, so A is marked regardless of path order.
        with tempfile.TemporaryDirectory() as tmp:
            runs = Path(tmp) / "runs"
            a = runs / "20261221T000000Z-A"
            a.mkdir(parents=True)
            (a / "results.json").write_text(json.dumps(results_record(
                "A", "ma", 768, {"code": quality(0.3, 0.4, 0.3, 0.3)},
                corpus_paths=("text.jsonl", "code.jsonl"))))
            b = runs / "20261221T000100Z-B"
            b.mkdir(parents=True)
            (b / "results.json").write_text(json.dumps(results_record(
                "B", "mb", 768, {"code": quality(0.7, 0.9, 0.6, 0.7)},
                corpus_paths=("code.jsonl", "text.jsonl"))))
            proc = run_cli("report", "--runs", str(runs))
            self.assertEqual(proc.returncode, 0, proc.stderr)
            a_row = next(l for l in proc.stdout.splitlines()
                         if l.startswith("| A "))
            self.assertIn("yes", a_row)


class ReportMissingRecords(unittest.TestCase):
    def test_no_records_fails_loudly(self):
        with tempfile.TemporaryDirectory() as tmp:
            proc = run_cli("report", "--runs", str(tmp))
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("results", proc.stderr)

    def test_malformed_results_record_fails_loudly(self):
        with tempfile.TemporaryDirectory() as tmp:
            runs = Path(tmp) / "runs"
            d = runs / "20261221T000000Z-X"
            d.mkdir(parents=True)
            (d / "results.json").write_text("{\"schema\": \"bogus\"}")
            proc = run_cli("report", "--runs", str(runs))
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("results/1", proc.stderr)

    def test_missing_runs_dir_fails_loudly(self):
        proc = run_cli("report", "--runs", "/nonexistent/runs-dir")
        self.assertNotEqual(proc.returncode, 0)


class ReportDominanceRule(unittest.TestCase):
    """Unit-level checks of the dominance predicate: >= on every axis and >
    on at least one, latency lower-is-better, unknown axes never dominate."""

    def test_equal_vectors_do_not_dominate(self):
        self.assertFalse(measure_dominates([1, 2, 3], [1, 2, 3]))

    def test_higher_better_axes(self):
        self.assertTrue(measure_dominates([2, 2], [1, 2]))
        self.assertFalse(measure_dominates([2, 1], [1, 2]))

    def test_latency_axis_is_lower_better(self):
        # axis index 1 flagged lower-is-better: 50ms dominates 80ms.
        self.assertTrue(measure_dominates([1, 50], [1, 80], lower_better=(1,)))
        self.assertFalse(measure_dominates([1, 80], [1, 50], lower_better=(1,)))


def measure_dominates(a, b, lower_better=()):
    return measure_report_dominates(a, b, lower_better)


def measure_report_dominates(a, b, lower_better):
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "measure_embeddings", SCRIPT)
    measure = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(measure)
    return measure.dominates(a, b, lower_better=lower_better)


if __name__ == "__main__":
    unittest.main()
