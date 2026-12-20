"""Tests for the dump re-score path (ticket 09, #11): `score --from-dump`.

Re-scores recorded native-width vectors (schema vectors/1, written by
`score --dump`) with no embedder at all — no ollama, no VRAM, no network.
Client-side MRL truncation + renormalization applies at serve time and is
the exact math the live embedder uses (shared helper).

Run: python3 -m unittest discover -s threads/embeddings/tests
"""

import hashlib
import importlib.util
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

_spec = importlib.util.spec_from_file_location("measure_embeddings", SCRIPT)
measure = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(measure)


def run_cli(*args):
    return subprocess.run(
        ["python3", str(SCRIPT), *args], capture_output=True, text=True
    )


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_dump(tmp, corpus_path, golden_path, corpus_rows, query_rows,
               corpus_sha=None, golden_sha=None):
    vector_rows = [v for _, v in corpus_rows] + [v for _, v in query_rows]
    # dims from the first row; a deliberately drifting row (loader test)
    # stays as written — the CLI loader must be the one to reject it.
    dims = len(vector_rows[0]) if vector_rows else 2
    provenance = {
        "schema": "vectors/1",
        "record": "provenance",
        "embedder": {"name": "E2", "params": {"model": "m", "dims": dims},
                     "dims": dims},
        "corpus": {
            "paths": [str(corpus_path)],
            "sha256s": [corpus_sha or sha256(corpus_path)],
        },
        "golden": {
            "path": str(golden_path),
            "sha256": golden_sha or sha256(golden_path),
            "ratified": True,
        },
    }
    lines = [json.dumps(provenance)]
    for cid, vector in corpus_rows:
        lines.append(json.dumps(
            {"record": "vector", "role": "corpus", "id": cid,
             "vector": vector}))
    for qid, vector in query_rows:
        lines.append(json.dumps(
            {"record": "vector", "role": "query", "id": qid,
             "vector": vector}))
    path = Path(tmp) / "vectors.jsonl"
    path.write_text("".join(line + "\n" for line in lines), encoding="utf-8")
    return path


class TruncateRenorm(unittest.TestCase):
    """The shared MRL truncation math: keep the first N components,
    renormalize. The live embedder and the dump re-score path must agree
    exactly."""

    def test_keep_first_n_and_renormalize(self):
        self.assertEqual(
            measure.truncate_renorm([3.0, 4.0, 99.0], 2), [0.6, 0.8]
        )

    def test_unit_input_stays_unit(self):
        vector = [1.0, 2.0, 3.0, 4.0]
        out = measure.truncate_renorm(vector, 3)
        self.assertAlmostEqual(measure.l2_norm(out), 1.0, places=12)
        self.assertEqual(len(out), 3)

    def test_past_native_width_fails_loudly(self):
        with self.assertRaises(SystemExit) as caught:
            measure.truncate_renorm([1.0, 2.0], 3)
        self.assertIn("truncate", str(caught.exception))

    def test_zero_truncated_vector_fails_loudly(self):
        with self.assertRaises(SystemExit) as caught:
            measure.truncate_renorm([0.0, 0.0, 1.0], 2)
        self.assertIn("zero", str(caught.exception))


class ScoreFromDump(unittest.TestCase):
    """Round-trip: score --dump, then score --from-dump with no embedder.
    The re-scored metrics must equal the live run's exactly — same vectors,
    same cosine math."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dump = Path(cls.tmp.name) / "vectors.jsonl"
        live = run_cli("score", "--dump", str(cls.dump))
        assert live.returncode == 0, live.stderr
        cls.live_record = json.loads(live.stdout)
        rescored = run_cli(
            "score", "--corpus", str(CORPUS), "--golden", str(GOLDEN),
            "--from-dump", str(cls.dump),
        )
        assert rescored.returncode == 0, rescored.stderr
        cls.rescored_record = json.loads(rescored.stdout)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_rescored_metrics_equal_live_metrics_exactly(self):
        self.assertEqual(
            self.rescored_record["metrics"], self.live_record["metrics"]
        )

    def test_record_provenance_cites_the_dump(self):
        record = self.rescored_record
        self.assertEqual(record["embedder"]["name"], "stub")
        self.assertEqual(record["embedder"]["dims"], self.live_record["embedder"]["dims"])
        self.assertEqual(record["from_dump"]["paths"], [str(self.dump)])
        self.assertEqual(record["from_dump"]["sha256s"], [sha256(self.dump)])

    def test_provenance_block_records_source_corpus_and_golden(self):
        # The dump's recorded corpus/golden provenance is quoted so a reader
        # can see what the vectors were computed against.
        record = self.rescored_record
        self.assertEqual(
            record["from_dump"]["corpus_sha256s"],
            self.live_record["corpus"]["sha256s"],
        )
        self.assertEqual(
            record["from_dump"]["golden_sha256"],
            self.live_record["golden"]["sha256"],
        )


class ScoreFromDumpTruncated(unittest.TestCase):
    """Truncation at re-score time: dims drop, renormalization happens, and
    a worked example pins the metric effect."""

    def test_truncate_dims_lowers_recorded_width(self):
        # Truncating the stub's fixture dump can hit an empty prefix (the
        # stub's vocabulary is sparse), so this test crafts dense 4-wide
        # vectors over the fixture corpus/golden — provenance rules are the
        # same, and every query still ranks its first relevant unit first
        # after truncation to 2 dims.
        corpus_doc = json.loads(CORPUS.read_text())
        golden_doc = json.loads(GOLDEN.read_text())
        patterns = [
            [1.0, 0.0, 0.0, 1.0], [0.0, 1.0, 1.0, 0.0], [1.0, 1.0, 0.0, 0.0],
        ]

        def norm(vector):
            n = math.sqrt(sum(x * x for x in vector))
            return [x / n for x in vector]

        pattern_of = {
            item["id"]: norm(patterns[i % 3])
            for i, item in enumerate(corpus_doc["items"])
        }
        corpus_rows = [
            (item["id"], pattern_of[item["id"]]) for item in corpus_doc["items"]
        ]
        query_rows = [
            (item["id"], pattern_of[item["relevant"][0]])
            for item in golden_doc["items"]
        ]
        with tempfile.TemporaryDirectory() as tmp:
            dump = write_dump(tmp, CORPUS, GOLDEN, corpus_rows, query_rows)
            proc = run_cli(
                "score", "--corpus", str(CORPUS), "--golden", str(GOLDEN),
                "--from-dump", str(dump), "--truncate-dims", "2",
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            record = json.loads(proc.stdout)
            self.assertEqual(record["embedder"]["dims"], 2)
            self.assertEqual(record["embedder"]["params"]["truncate"], 2)
            for block in record["metrics"]["per_workload"].values():
                self.assertEqual(block["hit@3"], 1.0)

    def test_truncation_target_past_dump_width_fails_loudly(self):
        with tempfile.TemporaryDirectory() as tmp:
            dump = Path(tmp) / "vectors.jsonl"
            self.assertEqual(
                run_cli("score", "--dump", str(dump)).returncode, 0)
            record = json.loads(dump.read_text().splitlines()[0])
            width = record["embedder"]["dims"]
            proc = run_cli(
                "score", "--corpus", str(CORPUS), "--golden", str(GOLDEN),
                "--from-dump", str(dump), "--truncate-dims", str(width + 1),
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("truncation target", proc.stderr)


class ScoreFromDumpValidation(unittest.TestCase):
    def _dump_lines(self, tmp, corpus_rows, query_rows, corpus_path,
                    golden_path, corpus_sha=None, golden_sha=None):
        return write_dump(
            tmp, corpus_path, golden_path, corpus_rows, query_rows,
            corpus_sha=corpus_sha, golden_sha=golden_sha,
        )

    def _corpus_and_golden(self, tmp):
        corpus = Path(tmp) / "corpus.json"
        corpus.write_text(json.dumps({"schema": "corpus/1", "items": [
            {"id": "u1", "workload": "text", "text": "alpha"},
            {"id": "u2", "workload": "text", "text": "beta"},
        ]}))
        golden = Path(tmp) / "golden.json"
        golden.write_text(json.dumps({
            "schema": "golden/1", "ratified": False,
            "items": [{"id": "g1", "workload": "text", "query": "alpha",
                       "relevant": ["u1"]}],
        }))
        return corpus, golden

    def test_missing_corpus_id_fails_loudly(self):
        with tempfile.TemporaryDirectory() as tmp:
            corpus, golden = self._corpus_and_golden(tmp)
            dump = self._dump_lines(
                tmp,
                corpus_rows=[("u1", [1.0, 0.0])],  # u2 missing
                query_rows=[("g1", [1.0, 0.0])],
                corpus_path=corpus, golden_path=golden,
            )
            proc = run_cli(
                "score", "--corpus", str(corpus), "--golden", str(golden),
                "--from-dump", str(dump),
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("u2", proc.stderr)

    def test_missing_query_id_fails_loudly(self):
        with tempfile.TemporaryDirectory() as tmp:
            corpus, golden = self._corpus_and_golden(tmp)
            dump = self._dump_lines(
                tmp,
                corpus_rows=[("u1", [1.0, 0.0]), ("u2", [0.0, 1.0])],
                query_rows=[],  # g1 missing
                corpus_path=corpus, golden_path=golden,
            )
            proc = run_cli(
                "score", "--corpus", str(corpus), "--golden", str(golden),
                "--from-dump", str(dump),
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("g1", proc.stderr)

    def test_conflicting_duplicate_vectors_fail_loudly(self):
        with tempfile.TemporaryDirectory() as tmp:
            corpus, golden = self._corpus_and_golden(tmp)
            first = self._dump_lines(
                tmp, corpus_rows=[("u1", [1.0, 0.0]), ("u2", [0.0, 1.0])],
                query_rows=[("g1", [1.0, 0.0])],
                corpus_path=corpus, golden_path=golden)
            second = Path(tmp) / "second.jsonl"
            second.write_text(first.read_text().replace(
                '"id": "u1", "vector": [1.0, 0.0]',
                '"id": "u1", "vector": [0.7, 0.7]'))
            proc = run_cli(
                "score", "--corpus", str(corpus), "--golden", str(golden),
                "--from-dump", str(first), "--from-dump", str(second),
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("u1", proc.stderr)

    def test_identical_duplicate_vectors_are_accepted(self):
        # The expected mixed-corpus shape: a text dump and a code dump from
        # two runs of the same candidate share the golden queries verbatim.
        with tempfile.TemporaryDirectory() as tmp:
            corpus, golden = self._corpus_and_golden(tmp)
            dump = self._dump_lines(
                tmp, corpus_rows=[("u1", [1.0, 0.0]), ("u2", [0.0, 1.0])],
                query_rows=[("g1", [1.0, 0.0])],
                corpus_path=corpus, golden_path=golden)
            proc = run_cli(
                "score", "--corpus", str(corpus), "--golden", str(golden),
                "--from-dump", str(dump), "--from-dump", str(dump),
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_mismatched_corpus_provenance_fails_loudly(self):
        # A dump recorded against other corpus files must not silently
        # score a different corpus — provenance is checked before anything
        # ranks.
        with tempfile.TemporaryDirectory() as tmp:
            corpus, golden = self._corpus_and_golden(tmp)
            dump = self._dump_lines(
                tmp, corpus_rows=[], query_rows=[],
                corpus_path=corpus, golden_path=golden,
                corpus_sha="d" * 64,
            )
            proc = run_cli(
                "score", "--corpus", str(corpus), "--golden", str(golden),
                "--from-dump", str(dump),
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("sha256", proc.stderr)

    def test_mismatched_golden_provenance_fails_loudly(self):
        with tempfile.TemporaryDirectory() as tmp:
            corpus, golden = self._corpus_and_golden(tmp)
            dump = self._dump_lines(
                tmp,
                corpus_rows=[("u1", [1.0, 0.0]), ("u2", [0.0, 1.0])],
                query_rows=[("g1", [1.0, 0.0])],
                corpus_path=corpus, golden_path=golden,
                golden_sha="f" * 64,
            )
            proc = run_cli(
                "score", "--corpus", str(corpus), "--golden", str(golden),
                "--from-dump", str(dump),
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("golden", proc.stderr)

    def test_inconsistent_vector_width_fails_loudly(self):
        with tempfile.TemporaryDirectory() as tmp:
            corpus, golden = self._corpus_and_golden(tmp)
            dump = self._dump_lines(
                tmp,
                corpus_rows=[("u1", [1.0, 0.0, 0.5]), ("u2", [0.0, 1.0])],
                query_rows=[("g1", [1.0, 0.0])],
                corpus_path=corpus, golden_path=golden,
            )
            proc = run_cli(
                "score", "--corpus", str(corpus), "--golden", str(golden),
                "--from-dump", str(dump),
            )
            self.assertNotEqual(proc.returncode, 0)
            # Provenance dims follow the first row; the drifting row (u2)
            # is named by the loader.
            self.assertIn("width drift", proc.stderr)
            self.assertIn("u2", proc.stderr)

    def test_embedder_flags_are_rejected_with_from_dump(self):
        with tempfile.TemporaryDirectory() as tmp:
            dump = Path(tmp) / "vectors.jsonl"
            self.assertEqual(
                run_cli("score", "--dump", str(dump)).returncode, 0)
            proc = run_cli(
                "score", "--corpus", str(CORPUS), "--golden", str(GOLDEN),
                "--from-dump", str(dump), "--candidate", "E2",
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("--from-dump", proc.stderr)

    def test_dump_and_from_dump_together_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            dump = Path(tmp) / "vectors.jsonl"
            proc = run_cli(
                "score", "--dump", str(dump),
                "--from-dump", str(dump),
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("--from-dump", proc.stderr)

    def test_zero_vector_is_loud_even_native(self):
        # A zero vector would silently zero every cosine — the same rule as
        # the live embedder, enforced at dump load.
        with tempfile.TemporaryDirectory() as tmp:
            corpus, golden = self._corpus_and_golden(tmp)
            dump = self._dump_lines(
                tmp,
                corpus_rows=[("u1", [1.0, 0.0]), ("u2", [0.0, 0.0])],
                query_rows=[("g1", [1.0, 0.0])],
                corpus_path=corpus, golden_path=golden,
            )
            proc = run_cli(
                "score", "--corpus", str(corpus), "--golden", str(golden),
                "--from-dump", str(dump), "--truncate-dims", "1",
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("zero", proc.stderr)


if __name__ == "__main__":
    unittest.main()
