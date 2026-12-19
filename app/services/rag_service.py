from __future__ import annotations

import time
from typing import Any

from app.services.hybrid_search import hybrid_rank
from app.services.ports import AuthContext, ChunkStorePort, EmbeddingPort, LLMSynthesizerPort, ScoredChunk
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
    ) -> None:
        self._store = store
        self._embedder = embedder
        self._synthesizer = synthesizer
        self._min_relevance_score = min_relevance_score

    def answer_question(self, auth: AuthContext, raw_payload: Any) -> dict[str, Any]:
        t0 = time.perf_counter()
        data = validate_query_payload(raw_payload)
        question = data["question"]
        top_k = data["top_k"]

        authorized_chunks = self._store.fetch_authorized_chunks(auth.roles)
        query_vec = self._embedder.embed(question)
        ranked = hybrid_rank(question, query_vec, authorized_chunks, top_k=top_k)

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

    def _filter_grounded(self, ranked: list[ScoredChunk]) -> list[ScoredChunk]:
        if not ranked:
            return []
        top_score = ranked[0].rrf_score
        if top_score < self._min_relevance_score:
            return []
        if ranked[0].bm25_score == 0.0 and ranked[0].vector_score < 0.25:
            return []
        return [
            s for s in ranked
            if s.rrf_score >= self._min_relevance_score and (s.bm25_score > 0.0 or s.vector_score >= 0.22)
        ]
