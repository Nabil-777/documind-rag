from __future__ import annotations

import time
from typing import Any

from app.services.hybrid_search import hybrid_rank
from app.services.ports import (
    AuthContext,
    ChunkStorePort,
    EmbeddingPort,
    LLMSynthesizerPort,
    ScoredChunk,
)
from app.validators.query_validator import validate_query_payload

REFUSAL_MESSAGE = (
    "I cannot answer this question reliably from the documents you are authorized to access. "
    "No matching grounded evidence met the minimum confidence threshold."
)


class RAGService:
    def __init__(
        self,
        store: ChunkStorePort,
        embedder: EmbeddingPort,
        synthesizer: LLMSynthesizerPort,
        *,
        min_relevance_score: float = 0.18,
        min_vector_score: float = 0.45,
        min_term_coverage: float = 0.35,
        candidate_pool: int = 50,
    ) -> None:
        self._store = store
        self._embedder = embedder
        self._synthesizer = synthesizer
        self._min_relevance_score = min_relevance_score
        self._min_vector_score = min_vector_score
        self._min_term_coverage = min_term_coverage
        self._candidate_pool = candidate_pool

    def answer_question(self, auth: AuthContext, raw_payload: Any) -> dict[str, Any]:
        t0 = time.perf_counter()
        data = validate_query_payload(raw_payload)
        question = data["question"]
        top_k = data["top_k"]

        query_vec = self._embedder.embed(question)
        # RBAC is applied by the store, before any ranking or synthesis
        candidates = self._store.search_candidates(
            auth.roles, question, query_vec, max(self._candidate_pool, top_k * 10)
        )
        ranked = hybrid_rank(
            question, query_vec, candidates, top_k=top_k, min_vector_score=self._min_vector_score
        )

        grounded = self._filter_grounded(ranked)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        if not grounded:
            return {
                "answer": REFUSAL_MESSAGE,
                "grounded": False,
                "citations": [],
                "latency_ms": latency_ms,
                "authorized_scope": sorted(auth.roles),
            }

        answer = self._synthesizer.synthesize(question, grounded)
        citations = [
            {
                "chunk_id": s.chunk.chunk_id,
                "doc_id": s.chunk.doc_id,
                "title": s.chunk.title,
                "page": s.chunk.page,
                "score": s.rrf_score,
                "bm25": s.bm25_score,
                "vector": s.vector_score,
                "excerpt": s.chunk.content[:180],
            }
            for s in grounded
        ]
        return {
            "answer": answer,
            "grounded": True,
            "citations": citations,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "authorized_scope": sorted(auth.roles),
        }

    def _is_evidence(self, s: ScoredChunk) -> bool:
        # Evidence is a chunk that covers enough of the question's key terms, or a
        # strong vector match (the path that lets neural embeddings answer paraphrases)
        return s.rrf_score >= self._min_relevance_score and (
            s.term_coverage >= self._min_term_coverage or s.vector_score >= self._min_vector_score
        )

    def _filter_grounded(self, ranked: list[ScoredChunk]) -> list[ScoredChunk]:
        if not ranked or not self._is_evidence(ranked[0]):
            return []
        return [s for s in ranked if self._is_evidence(s)]
