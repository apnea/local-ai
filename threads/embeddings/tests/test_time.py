"""External tests for the measure script's `time` seam (ticket 07, #9).

The time subcommand measures serving behaviour per configuration: bulk
indexing throughput (three runs per concurrency level) and query latency
p50/p95 at concurrency 1/4/8, with peak VRAM/RAM sampled alongside. Tests
drive the CLI with the stub embedder — no ollama, no VRAM, no network
(--no-gpu-sample drops the nvidia-smi sampler; RAM comes from /proc/meminfo).

Run: python3 -m unittest discover -s threads/embeddings/tests
"""

import json
import subprocess
import tempfile
import unittest
import hashlib
import importlib.util
from pathlib import Path

THREAD = Path(__file__).resolve().parent.parent
SCRIPT = THREAD / "measure-embeddings.py"
CORPUS = THREAD / "fixtures" / "corpus-fixture.json"

# The script's filename is not importable (dashes); load it as a module.
_spec = importlib.util.spec_from_file_location("measure_embeddings", SCRIPT)
measure = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(measure)


def run_cli(*args):
    return subprocess.run(
        ["python3", str(SCRIPT), *args], capture_output=True, text=True
    )


class TimeRecords(unittest.TestCase):
    """One `time` invocation writes the full protocol for one config: bulk
    records per (concurrency, run) and latency records per concurrency
    level, plus a timing-summary rollup on stdout and timing.json."""

    def run_time(self, out_dir, *extra):
        return run_cli(
            "time", "--embedder", "stub", "--no-gpu-sample",
            "--corpus", str(CORPUS),
            "--bulk-texts", "12", "--bulk-request-texts", "4",
            "--bulk-concurrency", "2", "3", "--bulk-runs", "2",
            "--latency-concurrency", "1", "2", "--latency-samples", "6",
            "--sample-interval", "0.005",
            "--out-dir", str(out_dir), *extra,
        )

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.out_dir = Path(self.tmp.name) / "run"
        self.proc = self.run_time(self.out_dir)

    def test_writes_bulk_latency_and_summary(self):
        self.assertEqual(self.proc.returncode, 0, self.proc.stderr)
        for name in (
            "bulk-c2-r1.json", "bulk-c2-r2.json",
            "bulk-c3-r1.json", "bulk-c3-r2.json",
            "latency-c1.json", "latency-c2.json", "timing.json",
        ):
            self.assertTrue((self.out_dir / name).is_file(), name)
        summary = json.loads((self.out_dir / "timing.json").read_text())
        self.assertEqual(json.loads(self.proc.stdout), summary)
        self.assertEqual(summary["schema"], "timing/1")
        self.assertEqual(summary["record"], "timing-summary")
        self.assertEqual(summary["embedder"]["name"], "stub")
        self.assertEqual(summary["script"]["sha256"], subprocess_sha256(SCRIPT))
        self.assertTrue(summary["config"]["warmup_discarded"])

    def test_bulk_record_fields(self):
        record = json.loads((self.out_dir / "bulk-c2-r1.json").read_text())
        self.assertEqual(record["schema"], "timing/1")
        self.assertEqual(record["record"], "bulk")
        # 8 fixture units requested at 12 -> all 8 sampled, stride 1.
        self.assertEqual(record["config"]["texts"], 8)
        self.assertEqual(record["config"]["concurrency"], 2)
        self.assertEqual(record["config"]["run"], 1)
        self.assertEqual(record["config"]["request_texts"], 4)
        # 8 texts / 4 per request = 2 requests; no sampling artefacts.
        self.assertEqual(record["requests"], 2)
        self.assertGreater(record["wall_s"], 0)
        self.assertGreater(record["texts_per_s"], 0)
        # The stub reports no engine usage: tokens stay null, never fake.
        self.assertIsNone(record["prompt_tokens"])
        self.assertIsNone(record["tokens_per_s"])
        # --no-gpu-sample: VRAM null, RAM measured from /proc/meminfo.
        self.assertIsNone(record["peak_vram_mib"])
        self.assertIsNone(record["baseline_vram_mib"])
        self.assertGreater(record["peak_ram_used_mib"], 0)

    def test_latency_record_fields(self):
        record = json.loads((self.out_dir / "latency-c2.json").read_text())
        self.assertEqual(record["schema"], "timing/1")
        self.assertEqual(record["record"], "latency")
        self.assertEqual(record["config"]["concurrency"], 2)
        self.assertEqual(record["config"]["samples"], 6)
        self.assertEqual(record["config"]["request_texts"], 1)
        self.assertEqual(len(record["latencies_ms"]), 6)
        for value in record["latencies_ms"]:
            self.assertGreater(value, 0)
        self.assertGreaterEqual(record["p95_ms"], record["p50_ms"])
        self.assertGreaterEqual(record["p50_ms"], min(record["latencies_ms"]))
        self.assertLessEqual(record["p95_ms"], max(record["latencies_ms"]))
        self.assertAlmostEqual(
            record["mean_ms"],
            sum(record["latencies_ms"]) / len(record["latencies_ms"]),
            places=6,
        )

    def test_summary_rollups_match_records(self):
        summary = json.loads((self.out_dir / "timing.json").read_text())
        self.assertEqual(len(summary["bulk"]), 4)
        self.assertEqual(len(summary["latency"]), 2)
        bulk = json.loads((self.out_dir / "bulk-c3-r2.json").read_text())
        rolled = [b for b in summary["bulk"] if b["file"] == "bulk-c3-r2.json"]
        self.assertEqual(len(rolled), 1)
        self.assertEqual(rolled[0]["texts_per_s"], bulk["texts_per_s"])
        lat = json.loads((self.out_dir / "latency-c1.json").read_text())
        rolled = [b for b in summary["latency"] if b["file"] == "latency-c1.json"]
        self.assertEqual(rolled[0]["p95_ms"], lat["p95_ms"])

    def test_corpus_provenance_recorded(self):
        summary = json.loads((self.out_dir / "timing.json").read_text())
        meta = summary["corpus"]
        self.assertEqual(meta["units"], 8)
        self.assertEqual(meta["sampled"], 8)
        self.assertEqual(meta["stride"], 1)
        self.assertEqual(meta["sha256"], subprocess_sha256(CORPUS))


def subprocess_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class TimeCorpusSampling(unittest.TestCase):
    """Stride sampling keeps bulk at ≈1,000 real chunks over bigger corpora
    and takes whole corpora as-is when they are already ≈ the target."""

    def test_stride_sampling_is_deterministic_and_recorded(self):
        with tempfile.TemporaryDirectory() as tmp:
            corpus = Path(tmp) / "corpus.jsonl"
            lines = [{"schema": "corpus-jsonl/1", "record": "provenance",
                      "workload": "text"}]
            for i in range(10):
                lines.append({"record": "unit", "id": f"u{i}",
                              "workload": "text", "text": f"word{i} body"})
            corpus.write_text("".join(json.dumps(l) + "\n" for l in lines))
            out_dir = Path(tmp) / "run"
            proc = run_cli(
                "time", "--embedder", "stub", "--no-gpu-sample",
                "--corpus", str(corpus),
                "--bulk-texts", "4", "--bulk-request-texts", "2",
                "--bulk-concurrency", "1", "--bulk-runs", "1",
                "--latency-concurrency", "1", "--latency-samples", "2",
                "--sample-interval", "0.005", "--out-dir", str(out_dir),
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            record = json.loads((out_dir / "bulk-c1-r1.json").read_text())
            # ceil(10/4) = 3 -> units 0,3,6,9: exactly 4 sampled, stride 3.
            self.assertEqual(record["config"]["texts"], 4)
            self.assertEqual(record["corpus"]["stride"], 3)
            self.assertEqual(record["corpus"]["sampled"], 4)
            self.assertEqual(record["corpus"]["units"], 10)

    def test_sampled_texts_are_whole_corpus_units(self):
        # The stub scores token overlap, so sampled texts must be verbatim
        # units: sampled subset of a 10-unit corpus at stride 3.
        units = [{"id": f"u{i}", "text": f"word{i} body"} for i in range(10)]
        texts, meta = measure.sample_corpus_texts(units, 4)
        self.assertEqual(meta["stride"], 3)
        self.assertEqual([t for t in texts], ["word0 body", "word3 body",
                                              "word6 body", "word9 body"])


class TimeValidation(unittest.TestCase):
    def test_nonpositive_settings_fail_loudly(self):
        cases = (
            ("--bulk-concurrency", "0"),
            ("--bulk-request-texts", "-1"),
            ("--bulk-texts", "0"),
            ("--bulk-runs", "0"),
            ("--latency-concurrency", "0"),
            ("--latency-samples", "-2"),
        )
        for flag, value in cases:
            with self.subTest(flag=flag):
                with tempfile.TemporaryDirectory() as tmp:
                    proc = run_cli(
                        "time", "--embedder", "stub", "--no-gpu-sample",
                        "--corpus", str(CORPUS),
                        "--bulk-concurrency", "1", "--bulk-runs", "1",
                        "--latency-concurrency", "1", "--latency-samples", "1",
                        flag, value, "--out-dir", str(Path(tmp) / "run"),
                    )
                    self.assertNotEqual(proc.returncode, 0)
                    self.assertTrue(proc.stderr.strip())

    def test_candidate_requires_ollama(self):
        with tempfile.TemporaryDirectory() as tmp:
            proc = run_cli(
                "time", "--embedder", "stub", "--no-gpu-sample",
                "--candidate", "E0", "--out-dir", str(Path(tmp) / "run"),
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("ollama", proc.stderr)


class Percentile(unittest.TestCase):
    """Nearest-rank percentile: an observed sample, never an interpolation."""

    def test_nearest_rank_definition(self):
        values = list(range(1, 21))
        self.assertEqual(measure.percentile(values, 0.50), 10)
        self.assertEqual(measure.percentile(values, 0.95), 19)
        self.assertEqual(measure.percentile(values, 1.0), 20)

    def test_single_sample(self):
        self.assertEqual(measure.percentile([7.5], 0.95), 7.5)

    def test_empty_sample_fails_loudly(self):
        with self.assertRaises(SystemExit):
            measure.percentile([], 0.5)

    def test_input_must_be_sorted(self):
        # The contract is an ascending list; a shuffled input is a caller
        # bug — detect it rather than return a quietly wrong percentile.
        with self.assertRaises(SystemExit):
            measure.percentile([3, 1, 2], 0.5)


class RamSampler(unittest.TestCase):
    def test_ram_sampler_reports_used_mib(self):
        used = measure.sample_ram_used_mib()
        self.assertIsNotNone(used)
        self.assertGreater(used, 0)


if __name__ == "__main__":
    unittest.main()
