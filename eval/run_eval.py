from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.adapters.embedder import DeterministicHashEmbedder, build_embedder
from app.adapters.llm_adapter import GroundedExtractiveSynthesizer
from app.adapters.memory_store import MemoryChunkStore
from app.adapters.reranker import LocalCrossEncoderReranker
from app.config import AppConfig
from app.services.ingestion_service import IngestionService
from app.services.ports import AuthContext, EmbeddingPort, RerankerPort
from app.services.rag_service import RAGService

CITATION_RE = re.compile(r"\[([a-zA-Z0-9._-]+#p\d+_c\d+)\]")


def run_benchmark(
    dataset_path: Path | None = None,
    *,
    embedder: EmbeddingPort | None = None,
    min_vector_score: float = 0.45,
    min_term_coverage: float = 0.35,
    reranker: RerankerPort | None = None,
    min_rerank_score: float = -9.0,
) -> dict[str, Any]:
    """Score retrieval, citations and refusals on eval/dataset.json.

    Queries carry a category: "lexical" (shares key words with the source),
    "paraphrase" (asks the same thing in other words), "rbac" (the answer exists
    but the role may not read it) and "unanswerable" (out of domain).
    """
    path = dataset_path or (ROOT / "eval" / "dataset.json")
    data = json.loads(path.read_text(encoding="utf-8"))

    store = MemoryChunkStore()
    embedder = embedder or DeterministicHashEmbedder(dimension=128)
    ingest = IngestionService(store, embedder)
    rag = RAGService(
        store, embedder, GroundedExtractiveSynthesizer(),
        min_relevance_score=0.18, min_vector_score=min_vector_score, min_term_coverage=min_term_coverage,
        reranker=reranker, min_rerank_score=min_rerank_score,
    )

    admin_auth = AuthContext(user_id="eval-admin", roles=frozenset({"admin"}))
    for doc in data["documents"]:
        ingest.ingest_document(admin_auth, doc)

    answerable = 0
    hit_at_5 = 0
    mrr_sum = 0.0
    valid_citations = 0
    answered = 0
    term_matches = 0
    unanswerable = 0
    correct_refusals = 0
    latencies: list[float] = []
    by_category: dict[str, list[int]] = defaultdict(lambda: [0, 0])  # [passed, total]

    for q in data["queries"]:
        auth = AuthContext(user_id=f"eval-{q['role']}", roles=frozenset({q["role"]}))
        res = rag.answer_question(auth, {"question": q["question"], "top_k": 5})
        latencies.append(float(res["latency_ms"]))

        if q["should_answer"]:
            answerable += 1
            cited_docs = [c["doc_id"] for c in res["citations"]]
            expected_doc = q["expected_doc_id"]
            by_category[q["category"]][1] += 1
            if expected_doc in cited_docs:
                hit_at_5 += 1
                by_category[q["category"]][0] += 1
                mrr_sum += 1.0 / (cited_docs.index(expected_doc) + 1)

            inline_ids = set(CITATION_RE.findall(res["answer"]))
            returned_ids = {c["chunk_id"] for c in res["citations"]}
            answered += res["grounded"]
            if res["grounded"] and inline_ids and inline_ids.issubset(returned_ids):
                valid_citations += 1

            ans_low = res["answer"].lower()
            if all(term.lower() in ans_low for term in q["expected_terms"]):
                term_matches += 1
        else:
            unanswerable += 1
            by_category[q["category"]][1] += 1
            if not res["grounded"] and not res["citations"]:
                correct_refusals += 1
                by_category[q["category"]][0] += 1

    latencies.sort()
    p95_idx = min(len(latencies) - 1, math.ceil(0.95 * len(latencies)) - 1)
    return {
        "total_queries": len(data["queries"]),
        "hit_at_5": round(hit_at_5 / max(1, answerable), 4),
        "mrr": round(mrr_sum / max(1, answerable), 4),
        "citation_accuracy": round(valid_citations / max(1, answerable), 4),
        # Of the answers actually given, how many cite only chunks that were retrieved
        "answered_citation_accuracy": round(valid_citations / max(1, answered), 4),
        "term_grounding_rate": round(term_matches / max(1, answerable), 4),
        "refusal_and_rbac_accuracy": round(correct_refusals / max(1, unanswerable), 4),
        "p95_latency_ms": round(latencies[p95_idx], 2) if latencies else 0.0,
        # Hit@5 for answerable categories, correct refusal rate for rbac/unanswerable
        "by_category": {
            cat: {"score": round(ok / total, 4), "queries": total} for cat, (ok, total) in sorted(by_category.items())
        },
    }


class _CachedModels:
    """Remembers embeddings and reranker scores, so a sweep runs each model once per text, not once per threshold."""

    def __init__(self, embedder: EmbeddingPort, reranker: RerankerPort | None) -> None:
        self.dimension = embedder.dimension
        self.embed = lru_cache(maxsize=None)(embedder.embed)
        self._embed_many = lru_cache(maxsize=None)(lambda texts: embedder.embed_many(list(texts)))
        self._score = lru_cache(maxsize=None)(lambda q, passages: reranker.score(q, list(passages)))

    def embed_many(self, texts: list[str]) -> list[tuple[float, ...]]:
        return self._embed_many(tuple(texts))

    def score(self, question: str, passages: list[str]) -> list[float]:
        return self._score(question, tuple(passages))


CATEGORIES = ("lexical", "paraphrase", "rbac", "unanswerable")


def sweep_threshold(dataset_path: Path, setting: str, values: list[float], **kwargs: Any) -> None:
    """Print the scores for a range of one threshold. Do not run it on the newest held-out set:
    a threshold chosen by looking at that set would make its score meaningless."""
    models = _CachedModels(kwargs["embedder"], kwargs["reranker"])
    kwargs = {**kwargs, "embedder": models, "reranker": models if kwargs["reranker"] else None}
    print(f"{setting}  hit@5  refusals  " + "  ".join(CATEGORIES))
    for t in values:
        m = run_benchmark(dataset_path, **{**kwargs, setting: t})
        cats = "  ".join(f"{m['by_category'][c]['score']:.2f}" for c in CATEGORIES)
        print(f"{t:>{len(setting)}.3f}  {m['hit_at_5']:.2f}   {m['refusal_and_rbac_accuracy']:.2f}      {cats}")


if __name__ == "__main__":
    # Uses the same environment variables as the app (EMBEDDING_PROVIDER, RERANKER, MIN_VECTOR_SCORE...)
    parser = argparse.ArgumentParser(description="Score retrieval, citations and refusals")
    parser.add_argument("--dataset", type=Path, default=ROOT / "eval" / "dataset.json")
    parser.add_argument(
        "--sweep", action="store_true", help="compare MIN_RERANK_SCORE values, or MIN_VECTOR_SCORE without a reranker"
    )
    args = parser.parse_args()

    cfg = AppConfig.from_env()
    settings: dict[str, Any] = {
        "embedder": build_embedder(
            cfg.embedding_provider, api_key=cfg.embedding_api_key, base_url=cfg.embedding_base_url,
            model=cfg.embedding_model, dimension=cfg.embedding_dim,
        ),
        "reranker": LocalCrossEncoderReranker(model=cfg.reranker_model) if cfg.reranker == "local" else None,
        "min_vector_score": cfg.min_vector_score,
        "min_term_coverage": cfg.min_term_coverage,
        "min_rerank_score": cfg.min_rerank_score,
    }
    if not args.sweep:
        print(json.dumps(run_benchmark(args.dataset, **settings), indent=2))
    elif settings["reranker"]:
        sweep_threshold(
            args.dataset, "min_rerank_score", [float(x) for x in range(-12, 3)], **settings
        )
    else:
        sweep_threshold(args.dataset, "min_vector_score", [x / 100 for x in range(40, 81, 2)], **settings)
