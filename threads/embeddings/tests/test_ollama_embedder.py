"""Tests for the ollama embedder client (ticket 04, GitHub issue #6).

The production embedder behind the internal seam: an ollama /v1/embeddings
client, configured per candidate (model tag, expected dims, base URL), with
client-side query-instruction support (the Qwen3 prefixed arm, E2) and
client-side MRL truncation + renormalization (the dimension sweep, ticket 09).

Per the thread spec's Testing Decisions the test path contains no ollama, no
VRAM, no network: the client's HTTP transport is injected, and the replays are
the recorded-shape responses in fixtures/ollama/ (ollama's OpenAI-compatible
/v1/embeddings schema).

Run: python3 -m unittest discover -s threads/embeddings/tests
"""

import hashlib
import importlib.util
import io
import json
import math
import subprocess
import unittest
from pathlib import Path
from urllib.error import HTTPError, URLError

THREAD = Path(__file__).resolve().parent.parent
SCRIPT = THREAD / "measure-embeddings.py"
FIXTURES = THREAD / "fixtures" / "ollama"

# The script's filename is not importable (dashes); load it as a module.
_spec = importlib.util.spec_from_file_location("measure_embeddings", SCRIPT)
measure = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(measure)


def load_fixture(name):
    return json.loads((FIXTURES / name).read_text())


def norm(vector):
    return math.sqrt(sum(v * v for v in vector))


def run_cli(*args):
    return subprocess.run(
        ["python3", str(SCRIPT), *args], capture_output=True, text=True
    )


class RecordingTransport:
    """Replays recorded responses in order, records every request."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def __call__(self, url, payload, timeout):
        self.calls.append((url, payload))
        if not self.responses:
            raise AssertionError("no recorded response left for this call")
        return self.responses.pop(0)


def make_embedder(responses, **overrides):
    config = {
        "name": "E0",
        "model": "nomic-embed-text",
        "dims": 8,
        "transport": RecordingTransport(responses),
    }
    config.update(overrides)
    return measure.OllamaEmbedder(**config)


class EmbedAgainstRecordedResponses(unittest.TestCase):
    """embed() on recorded /v1/embeddings fixture responses."""

    @classmethod
    def setUpClass(cls):
        cls.fixture = load_fixture("embeddings-8d.json")
        cls.embedder = make_embedder([cls.fixture])
        cls.vectors = cls.embedder.embed(["a", "b", "c", "d"])

    def test_one_normalized_vector_per_text(self):
        self.assertEqual(len(self.vectors), 4)
        for vector in self.vectors:
            self.assertAlmostEqual(norm(vector), 1.0, places=12)

    def test_vectors_assembled_by_response_index_and_renormalized(self):
        # Hand-derived from the fixture: e.g. index 0 is [3,0,0,0,0,0,0,4],
        # norm 5, so normalized [0.6, 0, ..., 0.8]; index 2 is uniform.
        self.assertEqual(self.vectors[0][0], 0.6)
        self.assertEqual(self.vectors[0][7], 0.8)
        expected_second = [5 / 13 if i == 1 else 12 / 13 if i == 6 else 0.0
                           for i in range(8)]
        for got, want in zip(self.vectors[1], expected_second):
            self.assertAlmostEqual(got, want, places=12)
        self.assertAlmostEqual(self.vectors[2][0], 1 / math.sqrt(8), places=12)
        self.assertAlmostEqual(self.vectors[3][2], 1 / math.sqrt(2), places=12)

    def test_unnormalized_server_vectors_are_normalized_client_side(self):
        # The seam contract is L2-normalized vectors; the fixture stores raw
        # magnitudes ([3,0,...,4] etc.), so normalization happened client-side.
        raw = self.fixture["data"][0]["embedding"]
        self.assertNotAlmostEqual(norm(raw), 1.0)

    def test_request_posts_batch_to_embeddings_endpoint(self):
        url, payload = self.embedder._transport.calls[0]
        self.assertTrue(url.endswith("/v1/embeddings"), url)
        self.assertEqual(payload["model"], "nomic-embed-text")
        self.assertEqual(payload["input"], ["a", "b", "c", "d"])

    def test_response_order_does_not_matter(self):
        shuffled = make_embedder([load_fixture("embeddings-8d-shuffled.json")])
        vectors = shuffled.embed(["a", "b", "c", "d"])
        self.assertEqual(vectors, self.vectors)


class QueryInstruction(unittest.TestCase):
    """Client-side query prefix: query-role batches get it, documents never."""

    PREFIX = (
        "Instruct: Given a user query, retrieve relevant passages that "
        "answer the query\nQuery: "
    )

    def test_query_batch_is_prefixed(self):
        embedder = make_embedder(
            [load_fixture("embeddings-8d-single.json")],
            name="E2",
            model="qwen3-embedding:0.6b",
            dims=8,
            query_prefix=self.PREFIX,
        )
        embedder.embed(["needle in haystack"], query=True)
        _, payload = embedder._transport.calls[0]
        self.assertEqual(payload["input"], [self.PREFIX + "needle in haystack"])

    def test_document_batch_is_never_prefixed(self):
        embedder = make_embedder(
            [load_fixture("embeddings-8d-single.json")],
            query_prefix=self.PREFIX,
        )
        embedder.embed(["plain chunk"], query=False)
        _, payload = embedder._transport.calls[0]
        self.assertEqual(payload["input"], ["plain chunk"])

    def test_without_prefix_config_even_queries_stay_raw(self):
        # The E1 arm: same model, no prefix — the prefix-discipline A/B.
        embedder = make_embedder([load_fixture("embeddings-8d-single.json")])
        embedder.embed(["needle in haystack"], query=True)
        _, payload = embedder._transport.calls[0]
        self.assertEqual(payload["input"], ["needle in haystack"])


class MrlTruncation(unittest.TestCase):
    """Client-side MRL truncation + renormalization (dimension sweep, ticket 09)."""

    def test_truncated_vectors_are_first_k_dims_renormalized(self):
        fixture = load_fixture("embeddings-8d.json")
        embedder = make_embedder([fixture], truncate=4)
        vectors = embedder.embed(["a", "b", "c", "d"])
        # Hand-derived from the fixture: index 0 truncated to [3,0,0,0]
        # renormalizes to [1,0,0,0]; index 2 to [0.5, 0.5, 0.5, 0.5].
        self.assertEqual(vectors[0], [1.0, 0.0, 0.0, 0.0])
        for value in vectors[2]:
            self.assertAlmostEqual(value, 0.5, places=12)
        for vector in vectors:
            self.assertAlmostEqual(norm(vector), 1.0, places=12)

    def test_effective_dims_is_the_truncation_target(self):
        embedder = make_embedder([load_fixture("embeddings-8d.json")], truncate=4)
        self.assertEqual(embedder.dims, 4)
        self.assertEqual(embedder.params["truncate"], 4)

    def test_truncation_past_served_dims_fails_loudly(self):
        embedder = make_embedder([load_fixture("embeddings-8d-single.json")], truncate=9)
        with self.assertRaises(SystemExit) as caught:
            embedder.embed(["a"])
        self.assertIn("9", str(caught.exception))
        self.assertIn("8", str(caught.exception))


class LoudFailures(unittest.TestCase):
    """Anything that would silently shift metrics exits with the numbers."""

    def test_configured_dims_disagreeing_with_served_width_fails_loudly(self):
        # The variant preflight: a mistagged model must stop the run, not
        # rescore with shifted vectors (story 2; the arctic open item).
        embedder = make_embedder(
            [load_fixture("embeddings-8d.json")],
            name="E4",
            model="snowflake-arctic-embed2:568m",
            dims=6,
        )
        with self.assertRaises(SystemExit) as caught:
            embedder.embed(["a"])
        message = str(caught.exception)
        self.assertIn("6", message)
        self.assertIn("8", message)
        self.assertIn("snowflake-arctic-embed2:568m", message)

    def test_wrong_embedding_count_fails_loudly(self):
        fixture = load_fixture("embeddings-8d.json")
        short = dict(fixture, data=fixture["data"][:3])
        embedder = make_embedder([short])
        with self.assertRaises(SystemExit) as caught:
            embedder.embed(["a", "b", "c", "d"])
        self.assertIn("expected 4", str(caught.exception))
        self.assertIn("got 3", str(caught.exception))

    def test_duplicate_response_index_fails_loudly(self):
        fixture = load_fixture("embeddings-8d.json")
        doubled = dict(fixture, data=[fixture["data"][0], dict(fixture["data"][0])])
        embedder = make_embedder([doubled])
        with self.assertRaises(SystemExit) as caught:
            embedder.embed(["a", "b"])
        self.assertIn("duplicate", str(caught.exception))

    def test_malformed_embedding_fails_loudly(self):
        cases = {
            "missing index": lambda e: dict(e, index=None),
            "missing embedding": lambda e: dict(e, embedding=[]),
            "index out of range": lambda e: dict(e, index=9),
            "not a list": lambda e: dict(e, embedding="vector"),
        }
        for name, mutate in cases.items():
            with self.subTest(case=name):
                fixture = load_fixture("embeddings-8d.json")
                broken = dict(fixture, data=[mutate(fixture["data"][0])])
                embedder = make_embedder([broken])
                with self.assertRaises(SystemExit) as caught:
                    embedder.embed(["a"])
                self.assertIn("malformed", str(caught.exception))

    def test_zero_vector_fails_loudly(self):
        fixture = load_fixture("embeddings-8d.json")
        zeroed = dict(fixture, data=[
            dict(fixture["data"][0], embedding=[0.0] * 8)
        ])
        embedder = make_embedder([zeroed])
        with self.assertRaises(SystemExit) as caught:
            embedder.embed(["a"])
        self.assertIn("zero or non-finite", str(caught.exception))

    def test_non_finite_vector_fails_loudly(self):
        # NaN passes a zero-norm guard (nan is truthy) and would shift every
        # cosine silently — the guard must catch it too.
        fixture = load_fixture("embeddings-8d-single.json")
        naned = dict(fixture, data=[
            dict(fixture["data"][0], embedding=[float("nan")] * 8)
        ])
        embedder = make_embedder([naned])
        with self.assertRaises(SystemExit) as caught:
            embedder.embed(["a"])
        self.assertIn("zero or non-finite", str(caught.exception))

    def test_non_dict_response_fails_loudly(self):
        embedder = make_embedder([["unexpected"]])
        with self.assertRaises(SystemExit) as caught:
            embedder.embed(["a"])
        self.assertIn("expected 1", str(caught.exception))


class SubBatching(unittest.TestCase):
    """Client-side sub-batching: ollama's tokenizer service resets on large
    cold batches (measured twice: ~2m50s, HTTP 400 'connection reset by
    peer'), so embed() splits the request — transport mechanics only; each
    text is embedded independently server-side."""

    def test_large_batches_split_into_ordered_requests(self):
        # One transport call per sub-batch, input order preserved across
        # calls, prefix applied within each sub-batch.
        fixture = load_fixture("embeddings-8d-single.json")
        responses = [dict(fixture) for _ in range(3)]
        embedder = make_embedder(responses, batch_size=1)
        vectors = embedder.embed(["a", "b", "c"], query=True)
        self.assertEqual(len(vectors), 3)
        inputs = [payload["input"] for _, payload in embedder._transport.calls]
        self.assertEqual(inputs, [["a"], ["b"], ["c"]])

    def test_exact_multiple_needs_no_extra_empty_request(self):
        fixture = load_fixture("embeddings-8d.json")
        two = dict(fixture, data=fixture["data"][:2])
        embedder = make_embedder([two, two], batch_size=2)
        vectors = embedder.embed(["a", "b", "c", "d"])
        self.assertEqual(len(vectors), 4)
        self.assertEqual(len(embedder._transport.calls), 2)

    def test_sub_batch_failure_names_its_slice(self):
        fixture = load_fixture("embeddings-8d-single.json")
        responses = [dict(fixture), {"object": "list", "data": []}]
        embedder = make_embedder(responses, batch_size=1)
        with self.assertRaises(SystemExit) as caught:
            embedder.embed(["a", "b"])
        self.assertIn("texts 1:2", str(caught.exception))


class EmptyBatch(unittest.TestCase):
    def test_empty_batch_returns_empty_without_calling_the_server(self):
        embedder = make_embedder([])  # transport with no responses at all
        self.assertEqual(embedder.embed([]), [])
        self.assertEqual(embedder._transport.calls, [])


class Registry(unittest.TestCase):
    """OLLAMA_CANDIDATES mirrors the experiment log's label registry."""

    def test_five_bake_off_candidates_match_the_log(self):
        # E0 baseline; E1/E2 the Qwen3 prefix-discipline A/B (same model);
        # E3/E4 the remaining candidates. Models per survey §5 phase-1 list.
        expected = {
            "E0": ("nomic-embed-text", 768),
            "E1": ("qwen3-embedding:0.6b", 1024),
            "E2": ("qwen3-embedding:0.6b", 1024),
            "E3": ("embeddinggemma:300m", 768),
            "E4": ("snowflake-arctic-embed2:568m", 1024),
        }
        self.assertEqual(set(measure.OLLAMA_CANDIDATES), set(expected))
        for label, (model, dims) in expected.items():
            entry = measure.OLLAMA_CANDIDATES[label]
            self.assertEqual(entry.model, model, label)
            self.assertEqual(entry.dims, dims, label)

    def test_only_the_qwen3_prefixed_arm_carries_an_instruction(self):
        for label, entry in measure.OLLAMA_CANDIDATES.items():
            prefixed = entry.query_prefix is not None
            self.assertEqual(prefixed, label == "E2", label)


class MakeEmbedderWiring(unittest.TestCase):
    def test_candidate_config_builds_the_client(self):
        embedder = measure.make_embedder("ollama", candidate="E2")
        self.assertIsInstance(embedder, measure.OllamaEmbedder)
        self.assertEqual(embedder.name, "E2")
        self.assertEqual(embedder.model, "qwen3-embedding:0.6b")
        self.assertEqual(embedder.dims, 1024)
        self.assertIn("Instruct:", embedder.query_prefix)
        self.assertEqual(embedder.base_url, measure.OLLAMA_BASE_URL)
        self.assertIsNone(embedder.truncate)

    def test_truncate_override_sets_effective_dims(self):
        embedder = measure.make_embedder("ollama", candidate="E1", truncate=512)
        self.assertEqual(embedder.dims, 512)
        self.assertEqual(embedder._dims, 1024)

    def test_truncate_past_candidate_dims_fails_before_any_request(self):
        with self.assertRaises(SystemExit) as caught:
            measure.make_embedder("ollama", candidate="E0", truncate=4096)
        self.assertIn("4096", str(caught.exception))
        self.assertIn("768", str(caught.exception))

    def test_ollama_without_candidate_fails_loudly(self):
        with self.assertRaises(SystemExit) as caught:
            measure.make_embedder("ollama")
        self.assertIn("candidate", str(caught.exception))

    def test_unknown_candidate_fails_loudly(self):
        with self.assertRaises(SystemExit) as caught:
            measure.make_embedder("ollama", candidate="E9")
        self.assertIn("E9", str(caught.exception))

    def test_candidate_flags_are_rejected_for_the_stub(self):
        with self.assertRaises(SystemExit):
            measure.make_embedder("stub", candidate="E2")
        with self.assertRaises(SystemExit):
            measure.make_embedder("stub", truncate=512)

    def test_stub_accepts_the_query_flag_and_stays_ignorant(self):
        # The seam gained a query role for instruction-capable embedders;
        # the stub must keep accepting it unchanged.
        stub = measure.make_embedder("stub")
        self.assertEqual(stub.embed(["same text"], query=True),
                         stub.embed(["same text"]))


class CliFlags(unittest.TestCase):
    """Loud misuse at the CLI exits before any request is attempted."""

    def test_ollama_without_candidate_exits_with_note(self):
        proc = run_cli("score", "--embedder", "ollama")
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("candidate", proc.stderr)

    def test_candidate_requires_ollama_embedder(self):
        proc = run_cli("score", "--embedder", "stub", "--candidate", "E2")
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("ollama", proc.stderr)

    def test_unknown_candidate_is_rejected_by_argparse(self):
        proc = run_cli("score", "--embedder", "ollama", "--candidate", "E9")
        self.assertEqual(proc.returncode, 2)
        self.assertIn("invalid choice", proc.stderr)


class ScoreThroughOllamaClient(unittest.TestCase):
    """Integration: score_all over the bundled fixtures with the real client,
    transport replaying deterministic per-text vectors (recorded shape).
    Each query's vector is its first golden unit's vector, so every golden item must rank
    first: hit@3 = MRR = nDCG = 1.0 per workload."""

    @classmethod
    def setUpClass(cls):
        corpus_doc = json.loads((THREAD / "fixtures" / "corpus-fixture.json").read_text())
        text_of = {item["id"]: item["text"] for item in corpus_doc["items"]}
        golden_doc = json.loads((THREAD / "fixtures" / "golden-fixture.json").read_text())
        gold_text_of_query = {
            item["query"]: text_of[item["relevant"][0]] for item in golden_doc["items"]
        }

        def vector_of(text):
            seed = hashlib.sha256(text.encode("utf-8")).digest()
            vec = [seed[i] / 255.0 for i in range(8)]
            n = norm(vec)
            return [v / n for v in vec]

        cls.calls = []

        def transport(url, payload, timeout):
            cls.calls.append(payload)
            texts = payload["input"]
            if len(cls.calls) == 2:  # second call: the queries
                prefix = measure.OLLAMA_CANDIDATES["E2"].query_prefix
                texts = [t[len(prefix):] for t in texts]
                vectors = [vector_of(gold_text_of_query[t]) for t in texts]
            else:
                vectors = [vector_of(t) for t in texts]
            return {
                "object": "list",
                "data": [
                    {"object": "embedding", "index": i, "embedding": v}
                    for i, v in enumerate(vectors)
                ],
                "model": "qwen3-embedding:0.6b",
                "usage": {"prompt_tokens": 1, "total_tokens": 1},
            }

        embedder = measure.OllamaEmbedder(
            name="E2-fixture",
            model="qwen3-embedding:0.6b",
            dims=8,  # fixture vectors; the real candidate expects 1024
            query_prefix=measure.OLLAMA_CANDIDATES["E2"].query_prefix,
            transport=transport,
        )
        corpus = measure.load_corpora([THREAD / "fixtures" / "corpus-fixture.json"])
        golden, _ = measure.load_golden(THREAD / "fixtures" / "golden-fixture.json")
        cls.metrics = measure.score_all(corpus, golden, embedder)

    def test_two_batches_corpus_then_queries(self):
        self.assertEqual(len(self.calls), 2)

    def test_documents_raw_queries_prefixed(self):
        prefix = measure.OLLAMA_CANDIDATES["E2"].query_prefix
        corpus_input = self.calls[0]["input"]
        query_input = self.calls[1]["input"]
        self.assertTrue(all(not t.startswith(prefix) for t in corpus_input))
        self.assertTrue(all(t.startswith(prefix) for t in query_input))

    def test_every_golden_item_ranks_first_on_client_vectors(self):
        for workload, block in self.metrics["per_workload"].items():
            self.assertEqual(block["hit@3"], 1.0, workload)
            self.assertEqual(block["mrr"], 1.0, workload)
            self.assertEqual(block["ndcg@10"], 1.0, workload)


class RealTransportErrorMapping(unittest.TestCase):
    """http_post_json maps HTTP/connection/read/parse failures to loud
    SystemExits. urlopen is patched — no socket is ever opened."""

    def _run(self, patched):
        saved = measure.urlopen
        measure.urlopen = lambda request, timeout: patched()
        try:
            with self.assertRaises(SystemExit) as caught:
                measure.http_post_json("http://127.0.0.1:11434/v1/embeddings",
                                       {"model": "m", "input": ["x"]}, 600.0)
        finally:
            measure.urlopen = saved
        return str(caught.exception)

    @staticmethod
    def _raise(exception):
        raise exception

    def test_http_error_includes_status_and_body_excerpt(self):
        error = HTTPError("http://x", 404, "Not Found", None,
                          io.BytesIO(b'{"error": "model not found"}'))
        message = self._run(lambda: self._raise(error))
        self.assertIn("404", message)
        self.assertIn("model not found", message)

    def test_connection_error_includes_the_reason(self):
        message = self._run(lambda: self._raise(URLError(TimeoutError("timed out"))))
        self.assertIn("cannot reach", message)
        self.assertIn("timed out", message)

    def test_read_side_timeout_is_loud_too(self):
        # urlopen succeeds but the read times out: OSError propagates raw,
        # outside URLError's wrapping — still must not become a traceback.
        message = self._run(lambda: self._raise(TimeoutError("read timed out")))
        self.assertIn("failed", message)
        self.assertIn("read timed out", message)

    def test_non_json_body_is_loud(self):
        class FakeResponse:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def read(self):
                return b"<html>not json</html>"

        message = self._run(FakeResponse)
        self.assertIn("not parseable as JSON", message)
        self.assertIn("/v1/embeddings", message)


class UsageAccounting(unittest.TestCase):
    """usage_prompt_tokens accumulates engine-reported prompt tokens across
    embed() calls (timing's tokens/sec, ticket 07); responses without usage
    add nothing. The counter is the delta source between a timing run's
    before/after reads."""

    def test_accumulates_across_calls_and_subbatches(self):
        calls = {"n": 0}

        def transport(url, payload, timeout):
            calls["n"] += 1
            texts = payload["input"]
            return {
                "data": [
                    {"index": i, "embedding": [1.0, 0.0, 0.0, 0.0]}
                    for i in range(len(texts))
                ],
                "usage": {"prompt_tokens": 3 * calls["n"]},
            }

        embedder = measure.OllamaEmbedder(
            "E", "m", 4, batch_size=2, transport=transport
        )
        embedder.embed(["a", "b", "c", "d", "e"])  # 3 sub-batch requests
        self.assertEqual(calls["n"], 3)
        self.assertEqual(embedder.usage_prompt_tokens, 3 + 6 + 9)
        embedder.embed(["f"])  # one more request
        self.assertEqual(embedder.usage_prompt_tokens, 3 + 6 + 9 + 12)

    def test_missing_usage_adds_nothing(self):
        def transport(url, payload, timeout):
            return {"data": [{"index": 0, "embedding": [1.0, 0.0, 0.0, 0.0]}]}

        embedder = measure.OllamaEmbedder("E", "m", 4, transport=transport)
        embedder.embed(["a"])
        self.assertEqual(embedder.usage_prompt_tokens, 0)


if __name__ == "__main__":
    unittest.main()
