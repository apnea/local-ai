#!/usr/bin/env python3
"""Measure script for the embeddings thread (GitHub issue #2, spec).

One external seam, this CLI; one internal, test-only seam, the embedder
interface `embed(texts, query=False) -> vectors` (L2-normalized float vectors
per text), implemented by the deterministic stub and by the ollama
/v1/embeddings client (ticket #04: per-candidate configs, client-side query
prefix, MRL truncation). Tests drive the CLI with the stub and the client
against recorded fixture responses — no ollama, no VRAM, no network. Runs
that load models are gated (GO-gate tickets).

Subcommands:
  score    Score a corpus + golden set per workload: Hit@3/Hit@5, MRR,
           nDCG@10, cosine separation for entity pairs. Emits a results
           record (JSON, schema `results/1`) on stdout.
  corpus   Export a corpus read-only from the codebase-index plugin store
           (issue #4): frozen JSONL keyed by content hash, provenance
           line first.
  variants Derive sweep-only corpus variants client-side from a frozen
           corpus (ticket #08): --window N fixed-window splitter (text)
           or --strip-header (code). Plugin untouched; variant ids are
           content hashes of the derived text.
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
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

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
    model-dependent similarity), which is the point of the seam. query marks
    the query-role batch for instruction-capable embedders (ticket 04); the
    stub ignores it.
    """

    name = "stub"
    params = {}

    def __init__(self):
        self._vocab = None

    @property
    def dims(self):
        return 0 if self._vocab is None else len(self._vocab)

    def embed(self, texts, query=False):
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
            norm = l2_norm(vec)
            if norm:
                vec = [v / norm for v in vec]
            vectors.append(vec)
        return vectors


def l2_norm(vector):
    return math.sqrt(sum(v * v for v in vector))


def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    if not dot:
        return 0.0
    return dot / (l2_norm(a) * l2_norm(b))


# Ollama's OpenAI-compatible endpoint, plus the per-candidate configs behind
# the bake-off labels (experiment log, label registry). dims is the native
# vector width the tag is expected to serve: the embedder validates measured
# widths against it loudly, so a mistagged variant (the outstanding arctic
# card check) fails on first embed instead of silently shifting every metric.
# E0 is the baseline (the stack being replaced, measured per the reference
# rule) and lives here only because it rides the same client.
OLLAMA_BASE_URL = "http://127.0.0.1:11434/v1"
EMBED_TIMEOUT_S = 600.0  # a candidate's first embed includes model load
# Sub-batch size for embed() requests. Measured on ollama 0.40.19: a single
# /v1/embeddings request tokenizing ~1,835 texts dies ~2m50s in with a
# tokenizer-service connection reset when the runner is cold (twice), while
# the same batch succeeds warm — so requests stay small. Transport mechanics
# only: each text is embedded independently server-side.
EMBED_BATCH_TEXTS = 256
CandidateConfig = namedtuple(
    "CandidateConfig", ("model", "dims", "base_url", "query_prefix"),
    defaults=(OLLAMA_BASE_URL, None),
)
OLLAMA_CANDIDATES = {
    "E0": CandidateConfig("nomic-embed-text", 768),
    "E1": CandidateConfig("qwen3-embedding:0.6b", 1024),
    "E2": CandidateConfig(
        "qwen3-embedding:0.6b",
        1024,
        # Qwen3-Embedding prefixes queries only, client-side (ollama adds no
        # instructions — survey §5); documents stay unprefixed.
        query_prefix=(
            "Instruct: Given a user query, retrieve relevant passages that "
            "answer the query\nQuery: "
        ),
    ),
    "E3": CandidateConfig("embeddinggemma:300m", 768),
    # Variant check outstanding (tag vs HF card, log open item): dims is the
    # expectation to validate against, not a verified fact.
    "E4": CandidateConfig("snowflake-arctic-embed2:568m", 1024),
}


def http_post_json(url, payload, timeout):
    """The real transport: POST JSON, return the parsed response body.

    Loud on HTTP, connection, mid-read and non-JSON failures, with a body
    excerpt or reason — a bare status or traceback would send the runner to
    ollama's logs for nothing."""
    request = Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=timeout) as response:
            body = response.read().decode("utf-8")
    except HTTPError as error:
        detail = error.read().decode("utf-8", "replace").strip()[:300]
        raise SystemExit(f"ollama embed: HTTP {error.code} from {url}: {detail}")
    except URLError as error:
        raise SystemExit(f"ollama embed: cannot reach {url}: {error.reason}")
    except OSError as error:  # read-side timeouts/resets skip URLError's wrap
        raise SystemExit(f"ollama embed: connection to {url} failed: {error}")
    try:
        return json.loads(body)
    except json.JSONDecodeError as error:
        raise SystemExit(
            f"ollama embed: {url} response not parseable as JSON "
            f"({error}) — body starts: {body[:120]!r}"
        )


class OllamaEmbedder:
    """Production embedder (ticket 04, GitHub issue #6): ollama's
    OpenAI-compatible /v1/embeddings client behind the internal seam.

    embed() posts the batch in sub-batches of EMBED_BATCH_TEXTS requests and
    returns one L2-normalized vector per text, assembled by response index
    (not list order). Config is per candidate (OLLAMA_CANDIDATES): model
    tag, expected native dims, base URL, optional query prefix (the Qwen3
    arm) and optional client-side MRL truncation. Loud failures on everything
    that would silently shift metrics: batch/index/count mismatches (with
    the failing sub-batch's text slice), measured vs configured widths (the
    variant preflight), truncation past the served width, zero or non-finite
    vectors. transport is injectable so tests replay recorded fixture
    responses with no ollama, no VRAM, no network.
    """

    def __init__(
        self,
        name,
        model,
        dims,
        base_url=OLLAMA_BASE_URL,
        query_prefix=None,
        truncate=None,
        batch_size=EMBED_BATCH_TEXTS,
        transport=http_post_json,
    ):
        self.name = name
        self.model = model
        self._dims = dims
        self.base_url = base_url
        self.query_prefix = query_prefix
        self.truncate = truncate
        self.batch_size = batch_size
        self._transport = transport

    @property
    def dims(self):
        """Effective vector width: truncation target when set, else native."""
        return self.truncate if self.truncate is not None else self._dims

    @property
    def params(self):
        """Candidate config for the results record (story 15 provenance)."""
        return {
            "model": self.model,
            "base_url": self.base_url,
            "dims": self._dims,
            "query_prefix": self.query_prefix,
            "truncate": self.truncate,
        }

    def embed(self, texts, query=False):
        vectors = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            vectors.extend(self._embed_batch(batch, query, start, len(texts)))
        return vectors

    def _embed_batch(self, texts, query, start, total):
        if not texts:
            return []
        input_texts = [
            self.query_prefix + text if query and self.query_prefix else text
            for text in texts
        ]
        response = self._transport(
            f"{self.base_url}/embeddings",
            {"model": self.model, "input": input_texts},
            EMBED_TIMEOUT_S,
        )
        data = response.get("data") if isinstance(response, dict) else None
        if not isinstance(data, list) or len(data) != len(texts):
            got = len(data) if isinstance(data, list) else type(data).__name__
            raise SystemExit(
                f"ollama embed: expected {len(texts)} embeddings in the "
                f"response, got {got} for texts {start}:{start + len(texts)} "
                f"of {total} ({self.model} at {self.base_url})"
            )
        by_index = {}
        for position, item in enumerate(data):
            index = item.get("index") if isinstance(item, dict) else None
            vector = item.get("embedding") if isinstance(item, dict) else None
            if (
                index not in range(len(texts))
                or not isinstance(vector, list)
                or not vector
                or not all(isinstance(v, (int, float)) for v in vector)
            ):
                raise SystemExit(
                    f"ollama embed: malformed embedding at data[{position}] "
                    f"(index={index!r}, embedding={type(vector).__name__}) "
                    f"for texts {start}:{start + len(texts)} of {total} "
                    f"({self.model} at {self.base_url})"
                )
            if index in by_index:
                raise SystemExit(
                    f"ollama embed: duplicate response index {index} "
                    f"({self.model} at {self.base_url})"
                )
            by_index[index] = vector
        return [self._finalize(by_index[i]) for i in range(len(texts))]

    def _finalize(self, vector):
        """Validate width, truncate (MRL), renormalize — in that order."""
        if len(vector) != self._dims:
            raise SystemExit(
                f"ollama embed: {self.model} served {len(vector)}-dim vectors, "
                f"candidate config expects {self._dims} — mistagged variant or "
                f"stale config (fix OLLAMA_CANDIDATES, never rescore silently)"
            )
        if self.truncate is not None:
            if self.truncate > len(vector):
                raise SystemExit(
                    f"ollama embed: truncation target {self.truncate} exceeds "
                    f"{self.model}'s served {len(vector)} dims"
                )
            vector = vector[: self.truncate]
        norm = l2_norm(vector)
        # A zero norm would crash the renormalize; a non-finite one (NaN/inf
        # components) would pass silently and shift every cosine — both fail.
        if not norm or not math.isfinite(norm):
            raise SystemExit(
                f"ollama embed: zero or non-finite vector from {self.model} — "
                f"refusing to renormalize (checkpoint the text that made it)"
            )
        return [v / norm for v in vector]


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


def map_golden_refs(corpus, golden, golden_path):
    """Resolve golden ids against the corpus, expanding across derived
    corpora (ticket 08).

    Golden ids reference parent units; a derived corpus (units carrying
    parent_id — window or header-strip arms) doesn't contain parent ids. A
    ref that misses the corpus resolves to the units derived from that
    parent, in golden parent order and window_index ascending within a
    parent. Grades: derived units inherit their parent's golden-order grade
    (tied — a parent's windows are equally relevant), direct refs keep the
    positional grade, so parent-corpus scoring is unchanged. Returns
    (items with relevant/hard_negatives expanded and relevant_grades
    attached, mapping summary or None when nothing expanded). Mixed
    parent+derived files are accepted: resolution is per id, so a derived
    text corpus can be scored alongside its unchanged parent code corpus.
    An id that resolves neither directly nor via parent_id fails loudly."""
    derived_by_parent = {}
    for unit in corpus.values():
        pid = unit.get("parent_id")
        if pid is not None:
            derived_by_parent.setdefault(pid, []).append(unit)

    def expand(item_id, ref):
        """(ids, expanded?) for one golden ref."""
        if ref in corpus:
            return [ref], False
        children = derived_by_parent.get(ref)
        if not children:
            raise SystemExit(
                f"{golden_path}: golden item {item_id} references "
                f"unknown corpus id {ref!r}"
            )
        return (
            [u["id"] for u in sorted(
                children, key=lambda u: (u.get("window_index", 0), u["id"])
            )],
            True,
        )

    items = []
    refs_expanded = 0
    items_mapped = 0
    for item in golden:
        relevant = item["relevant"]
        grades = {}
        new_relevant = []
        item_expanded = False
        for i, ref in enumerate(relevant):
            ids, expanded = expand(item["id"], ref)
            refs_expanded += expanded
            item_expanded |= expanded
            new_relevant.extend(ids)
            grades.update({cid: len(relevant) - i for cid in ids})
        new_item = dict(item, relevant=new_relevant, relevant_grades=grades)
        if item.get("hard_negatives"):
            new_negatives = []
            for ref in item["hard_negatives"]:
                ids, expanded = expand(item["id"], ref)
                refs_expanded += expanded
                item_expanded |= expanded
                new_negatives.extend(ids)
            new_item["hard_negatives"] = new_negatives
        items_mapped += item_expanded
        items.append(new_item)
    summary = None
    if refs_expanded:
        summary = {
            "rule": "containment via parent_id",
            "items_mapped": items_mapped,
            "refs_expanded": refs_expanded,
        }
    return items, summary


def rank_workload(query_vec, corpus_ids, corpus_vecs):
    scored = [
        (cosine(query_vec, corpus_vecs[cid]), cid) for cid in corpus_ids
    ]
    scored.sort(key=lambda pair: (-pair[0], pair[1]))
    return scored


def item_metrics(ranked, relevant, grades=None):
    ranks = {cid: pos for pos, (_, cid) in enumerate(ranked, start=1)}
    first = min((ranks[cid] for cid in relevant if cid in ranks), default=None)
    metrics = {}
    for k in RANK_CUTOFFS:
        metrics[f"hit@{k}"] = 1.0 if first is not None and first <= k else 0.0
    metrics["mrr"] = 1.0 / first if first is not None else 0.0
    if grades is None:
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


def score_all(corpus, golden, embedder, on_vectors=None):
    """Score every workload; optionally hand the raw vectors to `on_vectors`
    (corpus_id -> vector, and [(golden item id, query vector)]) so `--dump`
    can persist them (schema vectors/1) — the persistence never changes the
    embedding calls or the metrics."""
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
    query_vecs = embedder.embed([item["query"] for item in golden], query=True)
    if on_vectors is not None:
        on_vectors(
            corpus_vecs,
            list(zip((item["id"] for item in golden), query_vecs)),
        )

    per_item = {}
    for item, qvec in zip(golden, query_vecs):
        wl = item["workload"]
        ranked = rank_workload(qvec, corpus_ids[wl], corpus_vecs)
        metrics, ranks = item_metrics(
            ranked, item["relevant"], grades=item.get("relevant_grades")
        )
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
    # Dumps must stay native-width: truncation belongs to re-scoring a dump
    # (ticket 09), and a truncated dump could never be re-widened. Checked
    # before the embedder is built so the reason reported is the dump rule,
    # not the embedder's own --truncate-dims rejection.
    if args.dump and args.truncate_dims is not None:
        raise SystemExit(
            "score: --dump records native-width vectors (schema vectors/1) "
            "— run it without --truncate-dims; truncation belongs to "
            "re-scoring a recorded dump (ticket 09)"
        )
    corpus_paths = args.corpus or [THREAD_DIR / "fixtures" / "corpus-fixture.json"]
    corpus = load_corpora(corpus_paths)
    golden, ratified = load_golden(args.golden)
    expanded_golden, mapping = map_golden_refs(corpus, golden, args.golden)
    embedder = make_embedder(
        args.embedder, candidate=args.candidate, truncate=args.truncate_dims
    )
    collected = {}

    def collect_vectors(corpus_vecs, query_pairs):
        collected["corpus"] = corpus_vecs
        collected["queries"] = query_pairs

    metrics = score_all(
        corpus, expanded_golden, embedder,
        on_vectors=collect_vectors if args.dump else None,
    )
    record = {
        "schema": "results/1",
        "embedder": {"name": embedder.name, "params": embedder.params, "dims": embedder.dims},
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
    if args.dump:
        # Dump writes never change the metrics (score_all's embedding calls
        # are identical; the dump is derived after the fact).
        vector_rows = [
            {"record": "vector", "role": "corpus", "id": cid,
             "vector": collected["corpus"][cid]}
            for cid in sorted(collected["corpus"])
        ]
        vector_rows += [
            {"record": "vector", "role": "query", "id": qid, "vector": qvec}
            for qid, qvec in collected["queries"]
        ]
        write_corpus_jsonl(args.dump, {
            "schema": "vectors/1",
            "record": "provenance",
            "embedder": {
                "name": embedder.name, "params": embedder.params, "dims": embedder.dims
            },
            "corpus": record["corpus"],
            "golden": record["golden"],
        }, vector_rows)
    if mapping:
        record["golden_mapping"] = mapping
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


def load_corpus_jsonl(path):
    """Return (provenance, ordered units) from a frozen corpus-jsonl/1 file.

    The `variants` subcommand derives from frozen corpora only — the plugin
    store is upstream of this seam. corpus/1 single-JSON documents are
    rejected (loudly) so a hand-edited fixture can never pass for a frozen
    parent; unit validation matches load_corpus."""
    raw = Path(path).read_text(encoding="utf-8")
    lines = raw.splitlines()
    if not lines:
        raise SystemExit(f"{path}: empty file, expected corpus-jsonl/1")
    try:
        provenance = json.loads(lines[0])
    except json.JSONDecodeError as error:
        raise SystemExit(f"{path}: first line not JSON: {error}")
    if (
        not isinstance(provenance, dict)
        or provenance.get("schema") != "corpus-jsonl/1"
        or provenance.get("record") != "provenance"
    ):
        got = provenance.get("schema") if isinstance(provenance, dict) else "non-object"
        raise SystemExit(
            f"{path}: expected a corpus-jsonl/1 provenance line first, got {got!r}"
        )
    units = load_corpus(path)
    return provenance, units


def split_fixed_windows(text, window_words, unit_id):
    """Split text into fixed windows of `window_words` whitespace-delimited
    words. Windows are raw slices between word boundaries: interior
    whitespace (newlines, indentation) is preserved verbatim, only the
    boundary runs at window edges are dropped. Deterministic; the word count
    is the token proxy (ticket 08's 'fixed-window ... tokens')."""
    spans = [m.span() for m in re.finditer(r"\S+", text)]
    if not spans:
        raise SystemExit(
            f"variants: parent unit {unit_id} has no words — refusing to "
            "derive empty windows (checkpoint the unit)"
        )
    return [
        text[spans[i][0] : spans[min(i + window_words, len(spans)) - 1][1]]
        for i in range(0, len(spans), window_words)
    ]


def write_corpus_jsonl(out, provenance, records):
    """Atomically write a corpus-jsonl/1 file: provenance line, then one
    line per record (same discipline as cmd_corpus)."""
    lines = [json.dumps(provenance, separators=(",", ":"))]
    lines += [json.dumps(record, separators=(",", ":")) for record in records]
    out = out.expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text("".join(line + "\n" for line in lines), encoding="utf-8")
    os.replace(tmp, out)


def strip_header(text, unit_id):
    """Split the plugin's metadata header off the front of an embedded unit.

    Header shape (validated over all 1,835 units of both frozen corpora —
    zero ambiguous, zero false positives): line 1 '<Language> <type>
    ["<name>"]', line 2 'in <path>', an optional 'Purpose: ...' line, then a
    blank line before the body. Returns (header, body); (None, text) for a
    headerless unit. A header-like prefix without the blank separator fails
    loudly — the rule refuses to guess where a header ends."""
    lines = text.split("\n")
    # Headerless when line 2 isn't the header's 'in <path>' — including the
    # degenerate both-lines-'in '-prefixed case, where line 1 ('<Language>
    # <type>') can't be an 'in ' line, so there is no header to strip.
    if len(lines) < 3 or lines[0].startswith("in ") or not lines[1].startswith("in "):
        return None, text
    header_lines = 3 if lines[2].startswith("Purpose: ") else 2
    if lines[header_lines] != "":
        raise SystemExit(
            f"variants: parent unit {unit_id}: header-like prefix (second "
            f"line starts 'in ') but no blank line where the header ends — "
            f"refusing to guess (checkpoint the unit)"
        )
    return "\n".join(lines[:header_lines]), "\n".join(lines[header_lines + 1 :])


def variant_record(parent, vid, text, extra):
    """One derived unit: content-hash id, parent traceability, the parent's
    metadata inherited for context, plus the arm's extra fields
    (window_index / stripped_header). Field order is the frozen on-disk
    order — json.dumps preserves insertion order."""
    return {
        "record": "unit",
        "id": vid,
        "workload": parent["workload"],
        "text": text,
        "parent_id": parent["id"],
        **extra,
        "file_path": parent["file_path"],
        "node_type": parent["node_type"],
        "name": parent["name"],
        "language": parent["language"],
        "start_line": parent["start_line"],
        "end_line": parent["end_line"],
    }


def cmd_variants(args):
    if args.window is not None and args.strip_header:
        raise SystemExit("variants: --window and --strip-header are mutually exclusive")
    if args.window is None and not args.strip_header:
        raise SystemExit("variants: exactly one of --window / --strip-header is required")
    if args.window is not None and args.window < 1:
        raise SystemExit(f"variants: --window must be >= 1, got {args.window}")

    provenance, units = load_corpus_jsonl(args.corpus)
    parent_workload = provenance.get("workload")

    # Ticket 08 bounds each arm: window sizes go over the text corpus, the
    # header strip is code's arm. Wrong-workload parents fail loudly.
    if args.window is not None and parent_workload != "text":
        raise SystemExit(
            f"variants: --window applies to text-workload corpora, got "
            f"workload {parent_workload!r} (ticket 08: text sizes "
            f"256/512/1024; code's arm is --strip-header)"
        )
    if args.strip_header and parent_workload != "code":
        raise SystemExit(
            f"variants: --strip-header applies to code-workload corpora, got "
            f"workload {parent_workload!r} (ticket 08: the header strip is "
            f"the code arm)"
        )

    # Each arm produces derived rows as (sort_key, parent, extra, text):
    # sort_key is the representative rule for dedupe (min wins, mirroring
    # the parent harvest's deterministic representative), extra carries the
    # arm's traceability fields.
    if args.window is not None:
        transform = {
            "window_words": args.window,
            # Real BPE tokenizers average ~1.3 tokens per word; the sweep
            # compares window sizes relative to each other, so the proxy
            # only has to be monotonic — recorded here so no reader
            # mistakes word counts for true model tokens.
            "token_model": "whitespace-word (1 word ~ 1 token)",
        }
        derived = []
        for parent in units.values():
            for index, text in enumerate(
                split_fixed_windows(parent["text"], args.window, parent["id"])
            ):
                derived.append(
                    ((parent["id"], index), parent, {"window_index": index}, text)
                )
    else:
        transform = {"strip_header": True}
        derived = []
        for parent in units.values():
            header, body = strip_header(parent["text"], parent["id"])
            derived.append(((parent["id"],), parent, {"stripped_header": header}, body))

    # Same derived text from several parents dedupes like the parent harvest
    # does (one unit per distinct content hash).
    records_by_id = {}  # vid -> (sort_key, record)
    for key, parent, extra, text in derived:
        vid = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
        prev = records_by_id.get(vid)
        if prev is None or key < prev[0]:
            records_by_id[vid] = (key, variant_record(parent, vid, text, extra))
    records = [
        record
        for _, record in sorted(records_by_id.values(), key=lambda e: e[0])
    ]

    provenance = {
        "schema": "corpus-jsonl/1",
        "record": "provenance",
        "workload": parent_workload,
        "transform": transform,
        "parent": {
            "path": display_path(args.corpus),
            "sha256": file_sha256(args.corpus),
            "units": len(units),
        },
        "counts": {"derived_rows": len(derived), "units": len(records)},
    }
    write_corpus_jsonl(args.out, provenance, records)
    print(
        f"variants: wrote {len(records)} units "
        f"({len(derived)} derived rows) -> {args.out.expanduser()}",
        file=sys.stderr,
    )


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
    out = args.out.expanduser()
    write_corpus_jsonl(args.out, provenance, records)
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


def make_embedder(name, candidate=None, truncate=None):
    """Build the embedder behind the internal seam.

    stub: the deterministic offline embedder (test path). ollama: the
    /v1/embeddings client, configured per candidate from OLLAMA_CANDIDATES;
    truncate overrides the candidate's effective dims for the dimension
    sweep. Misuse (candidate flags on the stub, ollama without a candidate,
    truncation past the candidate's native dims) fails loudly here — before
    any request is attempted."""
    if name == "stub":
        if candidate is not None or truncate is not None:
            raise SystemExit(
                "--candidate/--truncate-dims only apply to --embedder ollama"
            )
        return StubEmbedder()
    if name == "ollama":
        labels = ", ".join(sorted(OLLAMA_CANDIDATES))
        if candidate is None:
            raise SystemExit(
                f"--embedder ollama requires --candidate (one of {labels})"
            )
        entry = OLLAMA_CANDIDATES.get(candidate)
        if entry is None:
            raise SystemExit(f"unknown ollama candidate {candidate!r} (one of {labels})")
        if truncate is not None and truncate > entry.dims:
            raise SystemExit(
                f"ollama candidate {candidate}: truncation target {truncate} "
                f"exceeds its configured native dims {entry.dims}"
            )
        return OllamaEmbedder(
            name=candidate,
            model=entry.model,
            dims=entry.dims,
            base_url=entry.base_url,
            query_prefix=entry.query_prefix,
            truncate=truncate,
        )
    raise SystemExit(f"unknown embedder {name!r}")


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
    p_score.add_argument("--embedder", choices=["stub", "ollama"], default="stub")
    p_score.add_argument(
        "--candidate", choices=sorted(OLLAMA_CANDIDATES), default=None,
        help="bake-off label (E0-E4, the experiment log's registry) "
             "configuring the ollama embedder",
    )
    p_score.add_argument(
        "--truncate-dims", type=int, default=None,
        help="client-side MRL truncation target + renormalization "
             "(dimension sweep, ticket 09); ollama embedder only",
    )
    p_score.add_argument(
        "--dump", type=Path, default=None,
        help="also write the vectors here, native width (schema vectors/1:"
             " provenance line, then one line per corpus id and per golden"
             " query) so a later pass re-scores with no re-embedding"
             " (tickets 08/09)",
    )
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

    p_variants = sub.add_parser(
        "variants",
        help="derive sweep-only corpus variants from a frozen corpus (ticket #08)",
        description=(
            "Derive sweep-only variants from a frozen corpus (corpus-jsonl/1)"
            " client-side: a fixed-window text splitter (--window, text"
            " corpora) or a metadata-header strip (--strip-header, code"
            " corpora). The plugin store is untouched and its chunker stays"
            " the owner of the original chunking; variant ids are content"
            " hashes of the derived text, traceable to the parent unit."
        ),
    )
    p_variants.add_argument(
        "--corpus", type=Path, required=True,
        help="parent frozen corpus (corpus-jsonl/1)",
    )
    p_variants.add_argument("--out", type=Path, required=True, help="variant JSONL output path")
    p_variants.add_argument(
        "--window", type=int, default=None,
        help="fixed-window size in words (token proxy); text-workload corpora only",
    )
    p_variants.add_argument(
        "--strip-header", action="store_true",
        help="strip the plugin's metadata header from chunk text; code-workload corpora only",
    )
    p_variants.set_defaults(func=cmd_variants)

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
