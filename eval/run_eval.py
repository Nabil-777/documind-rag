from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.adapters.embedder import DeterministicHashEmbedder, build_embedder
from app.adapters.llm_adapter import GroundedExtractiveSynthesizer
from app.adapters.memory_store import MemoryChunkStore
from app.config import AppConfig
from app.services.ingestion_service import IngestionService
from app.services.ports import AuthContext, EmbeddingPort
from app.services.rag_service import RAGService

CITATION_RE = re.compile(r"\[([a-zA-Z0-9._-]+#p\d+_c\d+)\]")


def run_benchmark(
    dataset_path: Path | None = None,
    *,
    embedder: EmbeddingPort | None = None,
    min_vector_score: float = 0.45,
    min_term_coverage: float = 0.35,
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


def sweep_vector_threshold(dataset_path: Path, embedder: EmbeddingPort, min_term_coverage: float) -> None:
    """Print the scores for a range of MIN_VECTOR_SCORE values. Run it on dataset.json only:
    a threshold chosen by looking at heldout.json would make the held-out score meaningless."""
    print("min_vector  hit@5  refusals  lexical  paraphrase  rbac  unanswerable")
    for step in range(40, 81, 2):
        t = step / 100
        m = run_benchmark(dataset_path, embedder=embedder, min_vector_score=t, min_term_coverage=min_term_coverage)
        cats = "  ".join(f"{m['by_category'][c]['score']:.2f}" for c in ("lexical", "paraphrase", "rbac", "unanswerable"))
        print(f"{t:>10.2f}  {m['hit_at_5']:.2f}   {m['refusal_and_rbac_accuracy']:.2f}      {cats}")


if __name__ == "__main__":
    # Uses the same environment variables as the app (EMBEDDING_PROVIDER, MIN_VECTOR_SCORE...)
    parser = argparse.ArgumentParser(description="Score retrieval, citations and refusals")
    parser.add_argument("--dataset", type=Path, default=ROOT / "eval" / "dataset.json")
    parser.add_argument("--sweep", action="store_true", help="compare MIN_VECTOR_SCORE values")
    args = parser.parse_args()

    cfg = AppConfig.from_env()
    emb = build_embedder(
        cfg.embedding_provider, api_key=cfg.embedding_api_key, base_url=cfg.embedding_base_url,
        model=cfg.embedding_model, dimension=cfg.embedding_dim,
    )
    if args.sweep:
        sweep_vector_threshold(args.dataset, emb, cfg.min_term_coverage)
    else:
        print(json.dumps(run_benchmark(
            args.dataset, embedder=emb,
            min_vector_score=cfg.min_vector_score, min_term_coverage=cfg.min_term_coverage,
        ), indent=2))
