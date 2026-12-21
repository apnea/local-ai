"""External tests for the measure script's `corpus` seam (GitHub issue #4).

Per the thread spec (GitHub issue #2, Testing Decisions): the CLI exports
corpora read-only from a codebase-index plugin store as frozen JSONL keyed by
content hash, and the export is idempotent (byte-identical re-runs). Tests
build synthetic plugin stores in a temp dir — the test path touches no real
store, no ollama, no VRAM, no network.

Run: python3 -m unittest discover -s threads/embeddings/tests
"""

import json
import sqlite3
import subprocess
import tempfile
import unittest
from pathlib import Path

THREAD = Path(__file__).resolve().parent.parent
SCRIPT = THREAD / "measure-embeddings.py"

# DDL mirrors the plugin store (open-codebase-index@0.40.2, schema_version 9),
# restricted to the tables the corpus export reads.
CHUNKS_DDL = """
CREATE TABLE chunks (
                chunk_id TEXT PRIMARY KEY,
                content_hash TEXT NOT NULL,
                file_path TEXT NOT NULL,
                start_line INTEGER NOT NULL,
                end_line INTEGER NOT NULL,
                node_type TEXT,
                name TEXT,
                language TEXT NOT NULL,
                blame_sha TEXT,
                blame_author TEXT,
                blame_author_email TEXT,
                blame_committed_at INTEGER,
                blame_summary TEXT,
                document_kind TEXT,
                page_start INTEGER,
                page_end INTEGER,
                source_text TEXT
            )
"""
EMBEDDINGS_DDL = """
CREATE TABLE embeddings (
                content_hash TEXT PRIMARY KEY,
                embedding BLOB NOT NULL,
                chunk_text TEXT NOT NULL,
                model TEXT NOT NULL,
                created_at INTEGER NOT NULL
            )
"""
METADATA_DDL = """
CREATE TABLE metadata (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            )
"""


def make_store(db_path, metadata=(), chunks=(), embeddings=()):
    """Create a synthetic plugin store. chunks: (chunk_id, content_hash,
    file_path, start_line, end_line, node_type, name, language) tuples.
    embeddings: (content_hash, chunk_text, model, created_at) tuples."""
    con = sqlite3.connect(db_path)
    try:
        con.execute(CHUNKS_DDL)
        con.execute(EMBEDDINGS_DDL)
        con.execute(METADATA_DDL)
        con.executemany("INSERT INTO metadata (key, value) VALUES (?, ?)", metadata)
        con.executemany(
            "INSERT INTO chunks (chunk_id, content_hash, file_path, start_line,"
            " end_line, node_type, name, language) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            chunks,
        )
        con.executemany(
            "INSERT INTO embeddings (content_hash, embedding, chunk_text, model,"
            " created_at) VALUES (?, ?, ?, ?, ?)",
            [(h, b"\x00" * 8, text, model, ts) for (h, text, model, ts) in embeddings],
        )
        con.commit()
    finally:
        con.close()


def run_cli(*args):
    return subprocess.run(
        ["python3", str(SCRIPT), *args], capture_output=True, text=True
    )


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


class CorpusExport(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db = Path(self.tmp.name) / "codebase.db"
        self.out = Path(self.tmp.name) / "corpus.jsonl"
        self.units = {
            "h-rust-000000000000": {
                "file_path": "src/app.rs", "node_type": "function",
                "name": "run_loop", "language": "rust",
                "start_line": 10, "end_line": 24,
                "text": "fn run_loop() { /* ping sensor */ }",
            },
            "h-md-00000000000000": {
                "file_path": "docs/setup.md", "node_type": "block",
                "name": "", "language": "markdown",
                "start_line": 1, "end_line": 6,
                "text": "markdown block\nin docs/setup.md\nPurpose: setup\n\n# Setup"
                        "\n- date: 2026-12-08",
            },
            "h-null-0000000000000": {
                "file_path": "scripts/x.py", "node_type": None,
                "name": None, "language": "python",
                "start_line": 3, "end_line": 3,
                "text": "print('hi')",
            },
        }
        make_store(
            self.db,
            metadata=[
                ("schema_version", "9"),
                ("index.createdAt", "2026-12-08T10:22:25.729Z"),
                ("index.embeddingModel", "nomic-embed-text"),
                ("index.embeddingDimensions", "768"),
                ("index.embeddingProvider", "custom"),
            ],
            chunks=[
                (f"chunk-{cid}", cid, u["file_path"], u["start_line"], u["end_line"],
                 u["node_type"], u["name"], u["language"])
                for cid, u in self.units.items()
            ],
            embeddings=[
                (cid, u["text"], "nomic-embed-text", 1796764429)
                for cid, u in self.units.items()
            ],
        )

    def export(self, *extra):
        return run_cli("corpus", "--db", str(self.db), "--out", str(self.out), *extra)

    def provenance(self, *extra):
        proc = self.export(*extra)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        lines = read_jsonl(self.out)
        return lines[0]

    def test_export_writes_units_keyed_by_content_hash_with_verbatim_fields(self):
        proc = self.export("--workload", "text")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        lines = read_jsonl(self.out)
        provenance = [line for line in lines if line.get("record") == "provenance"]
        units = [line for line in lines if line.get("record") == "unit"]
        self.assertEqual(len(provenance), 1)
        self.assertEqual(len(units), 3)
        self.assertEqual(provenance[0]["schema"], "corpus-jsonl/1")
        by_id = {u["id"]: u for u in units}
        self.assertEqual(sorted(by_id), sorted(self.units))
        for cid, want in self.units.items():
            got = by_id[cid]
            self.assertEqual(got["workload"], "text")
            # Embedded text is the plugin's chunk_text verbatim, metadata
            # headers (if any) included — including newlines.
            self.assertEqual(got["text"], want["text"])
            self.assertEqual(got["file_path"], want["file_path"])
            self.assertEqual(got["node_type"], want["node_type"])
            self.assertEqual(got["name"], want["name"])
            self.assertEqual(got["language"], want["language"])
            self.assertEqual(got["start_line"], want["start_line"])
            self.assertEqual(got["end_line"], want["end_line"])

    def test_provenance_records_source_counts_and_harvest_times(self):
        line = self.provenance("--workload", "text")
        self.assertEqual(line["workload"], "text")
        self.assertIsNone(line["filter"])
        self.assertEqual(line["source_db"], str(self.db))
        self.assertEqual(line["source_schema_version"], 9)
        self.assertEqual(line["embedding"], {
            "provider": "custom",
            "model": "nomic-embed-text",
            "dimensions": 768,
            "models_seen": ["nomic-embed-text"],
        })
        # Harvest times come from the store, not the wall clock — this is
        # what makes re-runs byte-identical.
        self.assertEqual(line["index_created_at"], "2026-12-08T10:22:25.729Z")
        self.assertEqual(line["last_indexed_at"], "2026-12-08T21:13:49Z")  # 1796764429
        self.assertEqual(line["counts"], {"chunk_rows": 3, "units": 3})

    def test_provenance_records_language_filter_and_scoped_counts(self):
        line = self.provenance("--workload", "code", "--language", "rust")
        self.assertEqual(line["filter"], {"language": "rust"})
        self.assertEqual(line["counts"], {"chunk_rows": 1, "units": 1})
        self.assertEqual(line["last_indexed_at"], "2026-12-08T21:13:49Z")

    def test_missing_store_fails_loudly(self):
        proc = run_cli(
            "corpus", "--db", str(Path(self.tmp.name) / "nope.db"),
            "--out", str(self.out), "--workload", "text",
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("nope.db", proc.stderr)
        self.assertFalse(self.out.exists())

    def test_idempotent_rerun_is_byte_identical(self):
        self.assertEqual(self.export("--workload", "text").returncode, 0)
        first = self.out.read_bytes()
        self.assertEqual(self.export("--workload", "text").returncode, 0)
        self.assertEqual(self.out.read_bytes(), first)


class CorpusDedup(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db = Path(self.tmp.name) / "codebase.db"
        self.out = Path(self.tmp.name) / "corpus.jsonl"
        # Two chunks share one content hash (identical text indexed in two
        # files); one chunk has no embedding row and must not appear.
        make_store(
            self.db,
            metadata=[("schema_version", "9")],
            chunks=[
                ("chunk-b", "h-dup", "zeta.rs", 40, 50, "function", "dup_fn", "rust"),
                ("chunk-a", "h-dup", "alpha.rs", 10, 20, "function", "dup_fn", "rust"),
                ("chunk-c", "h-dup", "alpha.rs", 5, 8, "block", "", "rust"),
                ("chunk-d", "h-lone", "beta.rs", 1, 2, None, None, "rust"),
            ],
            embeddings=[
                ("h-dup", "fn dup_fn() {}", "nomic-embed-text", 1796764429),
            ],
        )

    def export(self):
        return run_cli(
            "corpus", "--db", str(self.db), "--out", str(self.out),
            "--workload", "code",
        )

    def test_one_unit_per_content_hash_with_deterministic_representative(self):
        proc = self.export()
        self.assertEqual(proc.returncode, 0, proc.stderr)
        lines = read_jsonl(self.out)
        units = [line for line in lines if line.get("record") == "unit"]
        self.assertEqual(len(units), 1)
        unit = units[0]
        self.assertEqual(unit["id"], "h-dup")
        # Representative: min (file_path, start_line, end_line, name,
        # chunk_id) — alpha.rs:5 (chunk-c) wins over alpha.rs:10, zeta.rs:40.
        self.assertEqual(unit["file_path"], "alpha.rs")
        self.assertEqual(unit["start_line"], 5)
        self.assertEqual(unit["end_line"], 8)
        # Fields are the representative row's verbatim — chunk-c's empty
        # name, not the sibling rows' "dup_fn".
        self.assertEqual(unit["name"], "")
        prov = lines[0]
        self.assertEqual(prov["counts"], {"chunk_rows": 3, "units": 1})

    def test_chunk_without_embedding_is_excluded(self):
        proc = self.export()
        self.assertEqual(proc.returncode, 0, proc.stderr)
        ids = [u["id"] for u in read_jsonl(self.out) if u.get("record") == "unit"]
        self.assertNotIn("h-lone", ids)


class CorpusReadOnly(unittest.TestCase):
    """The store is opened mode=ro: live index files keep their mtimes, and
    committed-but-uncheckpointed WAL content is read through, not missed.

    The writer connection stays open for the whole test (wal_autocheckpoint
    off), so the CLI runs against a store whose -wal/-shm are live — the
    strictest stand-in for harvesting while the plugin holds the store.
    """

    def test_export_touches_no_live_file_and_reads_through_wal(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "codebase.db"
            out = Path(tmp) / "corpus.jsonl"
            writer = sqlite3.connect(db)
            self.addCleanup(writer.close)
            writer.execute("PRAGMA journal_mode=WAL")
            writer.execute("PRAGMA wal_autocheckpoint=0")
            writer.execute(CHUNKS_DDL)
            writer.execute(EMBEDDINGS_DDL)
            writer.execute(METADATA_DDL)
            writer.execute(
                "INSERT INTO chunks (chunk_id, content_hash, file_path,"
                " start_line, end_line, node_type, name, language) VALUES"
                " ('chunk-w', 'h-wal', 'live.rs', 1, 2, 'function', 'wal_fn',"
                " 'rust')"
            )
            # Committed into the WAL, not checkpointed into the main db.
            writer.execute(
                "INSERT INTO embeddings (content_hash, embedding, chunk_text,"
                " model, created_at) VALUES ('h-wal', ?, 'fn wal_fn() {}',"
                " 'nomic-embed-text', 1796764429)",
                (b"\x00" * 8,),
            )
            writer.commit()

            live = {p: p.stat() for p in (db, Path(str(db) + "-wal"), Path(str(db) + "-shm"))}

            proc = run_cli(
                "corpus", "--db", str(db), "--out", str(out), "--workload", "code"
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            units = [u for u in read_jsonl(out) if u.get("record") == "unit"]
            self.assertEqual([u["id"] for u in units], ["h-wal"])
            self.assertEqual(units[0]["text"], "fn wal_fn() {}")

            for path, before in live.items():
                after = path.stat()
                self.assertEqual(
                    (after.st_mtime_ns, after.st_size),
                    (before.st_mtime_ns, before.st_size),
                    f"live file touched: {path}",
                )


if __name__ == "__main__":
    unittest.main()
