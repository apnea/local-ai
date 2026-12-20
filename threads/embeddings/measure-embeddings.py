#!/usr/bin/env python3
"""Measure script for the embeddings thread (GitHub issue #2, spec).

One external seam, this CLI; one internal, test-only seam, the embedder
interface `embed(texts) -> vectors` (L2-normalized float vectors per text),
implemented by the stub here and by the ollama /v1/embeddings client later
(ticket #04). Tests drive the CLI externally with the stub — no ollama, no
VRAM, no network. Runs that load models are gated (GO-gate tickets).

Subcommands:
  score    Score a corpus + golden set per workload: Hit@3/Hit@5, MRR,
           nDCG@10, cosine separation for entity pairs. Emits a results
           record (JSON, schema `results/1`) on stdout.
  corpus   Export a corpus read-only from the codebase-index plugin store
           (issue #4): frozen JSONL keyed by content hash, provenance
           line first.
  time     Bulk-indexing throughput + query latency (ticket #07). Not
           implemented yet.
  report   Per-workload Pareto report (ticket #10). Not implemented yet.

Scoring is deterministic: cosine similarity over embedder vectors, ranked per
workload against that workload's pool (entity ranks over the text corpus —
entity golden items reference text units; ties break by item id). Golden items
reference corpus ids, `relevant` ordered best-first; entity items carry
`hard_negatives`; any item may be `held_out`.

Stdlib only.
"""

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import sqlite3
import sys
import tempfile
from collections import namedtuple
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote

THREAD_DIR = Path(__file__).resolve().parent
REPO_ROOT = THREAD_DIR.parents[1]
WORKLOADS = ("text", "code", "entity")
# Workloads the corpus subcommand can harvest. Entities have no separate
# corpus: entity golden items reference units of the text corpus.
CORPUS_WORKLOADS = ("code", "text")

# Per-corpus harvest facts behind the provenance line; units is the count of
# distinct content hashes.
HarvestSummary = namedtuple(
    "HarvestSummary", ("chunk_rows", "units", "models_seen", "last_indexed_at")
)
RANK_CUTOFFS = (3, 5)
NDCG_K = 10
AGG_KEYS = ("hit@3", "hit@5", "mrr", "ndcg@10")

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text):
    return _TOKEN_RE.findall(text.lower())


class StubEmbedder:
    """Deterministic offline embedder: unigram bag-of-words, L2-normalized.

    Fits its vocabulary on the first embed() call (the corpus batch, in the
    scorer's order) and reuses it afterwards; unseen tokens contribute
    nothing. Identical input -> identical vectors; overlapping vocabulary ->
    proportional cosine similarity. Production embedders differ (fixed dims,
    model-dependent similarity), which is the point of the seam.
    """

    name = "stub"

    def __init__(self):
        self._vocab = None

    @property
    def dims(self):
        return 0 if self._vocab is None else len(self._vocab)

    def embed(self, texts):
        if self._vocab is None:
            vocab = set()
            for text in texts:
                vocab.update(tokenize(text))
            self._vocab = {tok: i for i, tok in enumerate(sorted(vocab))}
        vectors = []
        for text in texts:
            vec = [0.0] * len(self._vocab)
            for tok in tokenize(text):
                idx = self._vocab.get(tok)
                if idx is not None:
                    vec[idx] += 1.0
            norm = math.sqrt(sum(v * v for v in vec))
            if norm:
                vec = [v / norm for v in vec]
            vectors.append(vec)
        return vectors


def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    if not dot:
        return 0.0
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


def load_corpus(path):
    raw = Path(path).read_text(encoding="utf-8")
    # Two accepted formats: corpus/1 (single JSON document, the test fixture)
    # and corpus-jsonl/1 (JSONL as exported by the `corpus` subcommand: a
    # provenance line first, then one line per distinct content hash). Issue
    # #5 scores golden ids against the exported corpora.
    try:
        doc = json.loads(raw)
    except json.JSONDecodeError:
        doc = None
    if isinstance(doc, dict) and doc.get("schema") == "corpus/1":
        units = doc.get("items", [])
    else:
        try:
            docs = [json.loads(line) for line in raw.splitlines() if line.strip()]
        except json.JSONDecodeError as error:
            raise SystemExit(f"{path}: not parseable as corpus/1 JSON or corpus-jsonl/1 JSONL: {error}")
        if (
            not docs
            or not isinstance(docs[0], dict)
            or docs[0].get("schema") != "corpus-jsonl/1"
            or docs[0].get("record") != "provenance"
        ):
            got = docs[0].get("schema") if isinstance(docs[:1][0], dict) else "non-object first line"
            raise SystemExit(
                f"{path}: expected corpus/1 JSON or corpus-jsonl/1 JSONL "
                f"starting with a provenance line, got {got!r}"
            )
        units = []
        for d in docs[1:]:
            # Loud on anything unexpected: a silently skipped line would
            # shrink the corpus and shift every metric.
            if not isinstance(d, dict) or d.get("record") != "unit":
                kind = d.get("record") if isinstance(d, dict) else type(d).__name__
                raise SystemExit(
                    f"{path}: unexpected record {kind!r} in corpus-jsonl/1 "
                    f"(expected one provenance line then unit lines)"
                )
            units.append(d)
    items = {}
    for item in units:
        for field in ("id", "workload", "text"):
            if field not in item:
                raise SystemExit(f"{path}: corpus item missing {field!r}: {item}")
        if item["workload"] not in WORKLOADS:
            raise SystemExit(
                f"{path}: corpus item {item['id']}: unknown workload {item['workload']!r}"
            )
        if item["id"] in items:
            raise SystemExit(f"{path}: duplicate corpus id {item['id']!r}")
        items[item["id"]] = item
    return items


def load_corpora(paths):
    corpus = {}
    for path in paths:
        for cid, item in load_corpus(path).items():
            if cid in corpus:
                raise SystemExit(
                    f"{path}: duplicate corpus id {cid!r} (already loaded "
                    f"from another --corpus file)"
                )
            corpus[cid] = item
    return corpus


def load_golden(path):
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    if doc.get("schema") != "golden/1":
        raise SystemExit(f"{path}: expected schema golden/1, got {doc.get('schema')!r}")
    # Ratification state is explicit, never implied: "ratified": false marks
    # an agent-drafted set pending operator ratification, true an
    # operator-ratified one (strictness per ticket 03 / issue #5; the flip
    # itself is ticket 05 / issue #7). Absence or a non-bool fails loudly so
    # the state cannot silently drift into results records.
    if "ratified" not in doc:
        raise SystemExit(
            f"{path}: golden doc missing ratification state: add "
            f'"ratified": false (agent-drafted pending ratification) '
            f'or "ratified": true (operator-ratified)'
        )
    if not isinstance(doc["ratified"], bool):
        raise SystemExit(
            f"{path}: golden \"ratified\" must be a bool, "
            f"got {doc['ratified']!r}"
        )
    ratified = doc["ratified"]
    items = []
    for item in doc.get("items", []):
        for field in ("id", "workload", "query", "relevant"):
            if field not in item:
                raise SystemExit(f"{path}: golden item missing {field!r}: {item}")
        if item["workload"] not in WORKLOADS:
            raise SystemExit(
                f"{path}: golden item {item['id']}: unknown workload {item['workload']!r}"
            )
        if not isinstance(item.get("relevant"), list) or not item["relevant"]:
            raise SystemExit(
                f"{path}: golden item {item['id']}: 'relevant' must be a non-empty list"
            )
        if "held_out" in item and not isinstance(item["held_out"], bool):
            raise SystemExit(
                f"{path}: golden item {item['id']}: 'held_out' must be a bool"
            )
        if "hard_negatives" in item and not isinstance(item["hard_negatives"], list):
            raise SystemExit(
                f"{path}: golden item {item['id']}: 'hard_negatives' must be a list"
            )
        items.append(item)
    return items, ratified


def check_golden_ids(corpus, golden, golden_path):
    for item in golden:
        for ref in item["relevant"] + item.get("hard_negatives", []):
            if ref not in corpus:
                raise SystemExit(
                    f"{golden_path}: golden item {item['id']} references "
                    f"unknown corpus id {ref!r}"
                )


def rank_workload(query_vec, corpus_ids, corpus_vecs):
    scored = [
        (cosine(query_vec, corpus_vecs[cid]), cid) for cid in corpus_ids
    ]
    scored.sort(key=lambda pair: (-pair[0], pair[1]))
    return scored


def item_metrics(ranked, relevant):
    ranks = {cid: pos for pos, (_, cid) in enumerate(ranked, start=1)}
    first = min((ranks[cid] for cid in relevant if cid in ranks), default=None)
    metrics = {}
    for k in RANK_CUTOFFS:
        metrics[f"hit@{k}"] = 1.0 if first is not None and first <= k else 0.0
    metrics["mrr"] = 1.0 / first if first is not None else 0.0
    grades = {cid: len(relevant) - i for i, cid in enumerate(relevant)}
    dcg = sum(
        grades[cid] / math.log2(pos + 1)
        for pos, (_, cid) in enumerate(ranked[:NDCG_K], start=1)
        if cid in grades
    )
    ideal = sorted(grades.values(), reverse=True)
    idcg = sum(g / math.log2(i + 1) for i, g in enumerate(ideal, start=1))
    metrics["ndcg@10"] = dcg / idcg if idcg else 0.0
    return metrics, ranks


def aggregate(blocks, extra_keys=()):
    if not blocks:
        return None
    keys = list(AGG_KEYS) + list(extra_keys)
    agg = {"n": len(blocks)}
    for key in keys:
        values = [b[key] for b in blocks if key in b]
        if values:
            agg[key] = round(sum(values) / len(values), 6)
    return agg


def workload_pools(corpus):
    """Retrieval pool per workload: the corpus units a workload ranks against.

    Entity has no separate corpus: entity golden items reference units of the
    text corpus (see the CORPUS_WORKLOADS note), so the entity pool is the
    text units plus any explicitly entity-stamped ones (the fixture stamps
    entity units; the exported corpora do not). Without the union, entity
    retrieval metrics over the real corpora would be structurally zero for
    every embedder, no matter how good.
    """
    pools = {}
    for wl in WORKLOADS:
        stamps = ("text", "entity") if wl == "entity" else (wl,)
        pools[wl] = [cid for cid, it in corpus.items() if it["workload"] in stamps]
    return pools


def score_all(corpus, golden, embedder):
    corpus_ids = workload_pools(corpus)
    used = {item["workload"] for item in golden}
    for wl in sorted(used):
        if not corpus_ids[wl]:
            present = sorted({it["workload"] for it in corpus.values()})
            raise SystemExit(
                f"golden workload {wl!r} has no corpus units to rank against "
                f"(corpus workloads present: {present})"
            )
    flat = [corpus[cid]["text"] for wl in WORKLOADS for cid in corpus_ids[wl]]
    corpus_vecs = dict(zip(
        [cid for wl in WORKLOADS for cid in corpus_ids[wl]],
        embedder.embed(flat),
    ))
    query_vecs = embedder.embed([item["query"] for item in golden])

    per_item = {}
    for item, qvec in zip(golden, query_vecs):
        wl = item["workload"]
        ranked = rank_workload(qvec, corpus_ids[wl], corpus_vecs)
        metrics, ranks = item_metrics(ranked, item["relevant"])
        if wl == "entity" and item.get("hard_negatives"):
            pos = [cosine(qvec, corpus_vecs[cid]) for cid in item["relevant"]]
            neg = [cosine(qvec, corpus_vecs[cid]) for cid in item["hard_negatives"]]
            metrics["separation"] = sum(pos) / len(pos) - sum(neg) / len(neg)
        per_item[item["id"]] = (item, metrics)

    per_workload = {}
    for wl in WORKLOADS:
        blocks = [m for (item, m) in per_item.values() if item["workload"] == wl]
        agg = aggregate(blocks, extra_keys=("separation",))
        if agg is not None:
            per_workload[wl] = agg

    held_out = [m for (item, m) in per_item.values() if item.get("held_out")]
    # Per-workload scores are the decision surface (spec user story 7: no
    # blended score); held-out is the untuned subset (story 5).
    record_metrics = {"per_workload": per_workload}
    if held_out:
        record_metrics["held_out"] = aggregate(held_out)
    return record_metrics


def cmd_score(args):
    corpus_paths = args.corpus or [THREAD_DIR / "fixtures" / "corpus-fixture.json"]
    corpus = load_corpora(corpus_paths)
    golden, ratified = load_golden(args.golden)
    check_golden_ids(corpus, golden, args.golden)
    embedder = make_embedder(args.embedder)
    metrics = score_all(corpus, golden, embedder)
    record = {
        "schema": "results/1",
        "embedder": {"name": embedder.name, "params": {}, "dims": embedder.dims},
        "corpus": {
            "paths": [display_path(p) for p in corpus_paths],
            "sha256s": [file_sha256(p) for p in corpus_paths],
        },
        "golden": {
            "path": display_path(args.golden),
            "sha256": file_sha256(args.golden),
            "ratified": ratified,
        },
        "metrics": metrics,
    }
    line = json.dumps(record, indent=2)
    print(line)
    if args.out:
        Path(args.out).write_text(line + "\n", encoding="utf-8")


def iso_utc(epoch_seconds):
    return datetime.fromtimestamp(epoch_seconds, tz=timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )


@contextmanager
def readonly_store(db_path):
    """Yield a strictly read-only sqlite connection to a plugin store.

    When -wal/-shm siblings exist (a live store), the db, -wal and -shm are
    first byte-copied to a private snapshot and the snapshot is opened
    mode=ro: a mode=ro reader still writes wal-index read-marks through the
    mmap'd -shm, which can bump its mtime on writeback (measured), so the
    live files are never opened by sqlite at all. immutable=1 was rejected:
    it ignores -wal content (measured: 1093 vs the true 1109 rows). A store
    mutating mid-copy fails loudly on the snapshot (readonly recovery), never
    silently. Without sidecars the db is opened in place, mode=ro."""
    path = Path(db_path).expanduser().resolve()
    if not path.is_file():
        raise SystemExit(f"corpus: no such store: {path}")
    sidecars = [Path(str(path) + suffix) for suffix in ("-wal", "-shm")]
    tmp = None
    store_path = path
    if any(sidecar.exists() for sidecar in sidecars):
        tmp = tempfile.TemporaryDirectory(prefix="corpus-snapshot-")
        for file_path in [path, *sidecars]:
            if file_path.exists():
                shutil.copyfile(file_path, Path(tmp.name) / file_path.name)
        store_path = Path(tmp.name) / path.name
    con = sqlite3.connect(f"file:{quote(str(store_path))}?mode=ro", uri=True)
    con.execute("PRAGMA query_only = ON")
    try:
        yield con
    finally:
        con.close()
        if tmp is not None:
            tmp.cleanup()


def harvest_units(con, language=None, workload=None):
    """Read chunks joined to their embeddings. Returns (unit records sorted
    by id, HarvestSummary). One record per distinct content_hash — the plugin
    stores one embedding per unique text, so several chunks may share a hash;
    the representative is the min (file_path, start_line, end_line, name,
    chunk_id), picked deterministically so re-runs are byte-identical."""
    sql = """
        SELECT c.content_hash, c.file_path, c.node_type, c.name, c.language,
               c.start_line, c.end_line, c.chunk_id, e.chunk_text, e.model,
               e.created_at
        FROM chunks c
        JOIN embeddings e ON e.content_hash = c.content_hash
    """
    params = []
    if language:
        sql += " WHERE c.language = ?"
        params.append(language)
    rows = con.execute(sql, params).fetchall()

    by_hash = {}
    for (content_hash, file_path, node_type, name, lang, start_line, end_line,
         chunk_id, chunk_text, model, created_at) in rows:
        unit = {
            "record": "unit",
            "id": content_hash,
            "workload": workload,
            "text": chunk_text,
            "file_path": file_path,
            "node_type": node_type,
            "name": name,
            "language": lang,
            "start_line": start_line,
            "end_line": end_line,
        }
        key = (file_path, start_line, end_line, name or "", chunk_id)
        prev = by_hash.get(content_hash)
        if prev is None or key < prev[0]:
            by_hash[content_hash] = (key, unit, model, created_at)
    records = [entry[1] for _, entry in sorted(by_hash.items())]
    summary = HarvestSummary(
        chunk_rows=len(rows),
        units=len(records),
        models_seen=sorted({entry[2] for entry in by_hash.values()}),
        last_indexed_at=max((entry[3] for entry in by_hash.values()), default=None),
    )
    return records, summary


def cmd_corpus(args):
    with readonly_store(args.db) as con:
        meta = dict(con.execute(
            "SELECT key, value FROM metadata WHERE key IN "
            "('schema_version', 'index.createdAt', 'index.embeddingProvider',"
            " 'index.embeddingModel', 'index.embeddingDimensions')"
        ).fetchall())
        records, summary = harvest_units(
            con, language=args.language, workload=args.workload
        )

    provenance = {
        "schema": "corpus-jsonl/1",
        "record": "provenance",
        "workload": args.workload,
        "filter": {"language": args.language} if args.language else None,
        "source_db": display_path(Path(args.db).expanduser()),
        "source_schema_version": int(meta["schema_version"]) if "schema_version" in meta else None,
        "embedding": {
            "provider": meta.get("index.embeddingProvider"),
            "model": meta.get("index.embeddingModel"),
            "dimensions": int(meta["index.embeddingDimensions"]) if "index.embeddingDimensions" in meta else None,
            "models_seen": summary.models_seen,
        },
        "index_created_at": meta.get("index.createdAt"),
        "last_indexed_at": (
            iso_utc(summary.last_indexed_at)
            if summary.last_indexed_at is not None else None
        ),
        "counts": {"chunk_rows": summary.chunk_rows, "units": summary.units},
    }
    lines = [json.dumps(provenance, separators=(",", ":"))]
    lines += [json.dumps(unit, separators=(",", ":")) for unit in records]
    out = args.out.expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text("".join(line + "\n" for line in lines), encoding="utf-8")
    os.replace(tmp, out)
    print(
        f"corpus: wrote {summary.units} units "
        f"({summary.chunk_rows} chunk rows) -> {out}",
        file=sys.stderr,
    )


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def display_path(path):
    """Repo-root-relative when possible, so results records stay byte-stable
    across machines (the sha256 carries content identity; the path is only
    provenance for humans)."""
    try:
        return str(Path(path).resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def make_embedder(name):
    if name == "stub":
        return StubEmbedder()
    raise SystemExit(f"unknown embedder {name!r}")  # ollama client lands with ticket #06


def not_implemented(name, ticket):
    def handler(_args):
        print(f"{name}: not implemented yet (ticket #{ticket})", file=sys.stderr)
        raise SystemExit(2)

    return handler


def make_parser():
    parser = argparse.ArgumentParser(
        prog="measure-embeddings.py", description=__doc__.splitlines()[0]
    )
    sub = parser.add_subparsers(dest="command", required=True, metavar="command")

    p_score = sub.add_parser("score", help="score a corpus + golden set (stub or ollama)")
    p_score.add_argument(
        "--corpus", type=Path, action="append", default=None,
        help="corpus file (corpus/1 JSON or corpus-jsonl/1 JSONL); "
             "repeat to score a golden set spanning several corpora "
             "(default: the fixture corpus)",
    )
    p_score.add_argument("--golden", type=Path, default=THREAD_DIR / "fixtures" / "golden-fixture.json")
    p_score.add_argument("--embedder", choices=["stub"], default="stub")
    p_score.add_argument("--out", type=Path, default=None, help="also write the results record here")
    p_score.set_defaults(func=cmd_score)

    p_corpus = sub.add_parser(
        "corpus",
        help="export a corpus read-only from a plugin store (issue #4)",
        description=(
            "Harvest chunks joined to embeddings from a codebase-index plugin"
            " store, strictly read-only, and freeze them as JSONL"
            " (schema corpus-jsonl/1): a provenance line, then one line per"
            " distinct content hash with the embedded text verbatim."
        ),
    )
    p_corpus.add_argument("--db", type=Path, required=True, help="plugin store codebase.db to harvest")
    p_corpus.add_argument("--out", type=Path, required=True, help="frozen JSONL output path")
    p_corpus.add_argument(
        "--workload", choices=CORPUS_WORKLOADS, required=True,
        help="workload label stamped on every unit",
    )
    p_corpus.add_argument(
        "--language", default=None,
        help="only include chunks with this language (e.g. rust)",
    )
    p_corpus.set_defaults(func=cmd_corpus)

    p_time = sub.add_parser("time", help="bulk + latency timing runs (ticket #07)")
    p_time.set_defaults(func=not_implemented("time", 7))

    p_report = sub.add_parser("report", help="per-workload Pareto report (ticket #10)")
    p_report.set_defaults(func=not_implemented("report", 10))

    return parser


def main(argv=None):
    args = make_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
