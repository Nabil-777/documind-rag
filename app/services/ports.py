from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol


@dataclass(frozen=True)
class DocumentChunk:
    chunk_id: str
    doc_id: str
    title: str
    page: int
    content: str
    allowed_roles: tuple[str, ...]
    embedding: tuple[float, ...] = field(default_factory=tuple)
    metadata: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class ScoredChunk:
    chunk: DocumentChunk
    bm25_score: float
    vector_score: float
    rrf_score: float
    # Share of the question's IDF weight whose terms appear in this chunk (0..1)
    term_coverage: float = 0.0
    # Raw reranker score, set only when a reranker is configured. It then decides the order
    rerank_score: float | None = None


@dataclass(frozen=True)
class AuthContext:
    user_id: str
    roles: frozenset[str]
    # Tokens minted by the public demo endpoint. They may be refused writes (see IngestionService).
    is_demo: bool = False


class ChunkStorePort(Protocol):
    def upsert_document_chunks(self, doc_id: str, chunks: list[DocumentChunk]) -> int: ...
    def list_documents(self, roles: frozenset[str]) -> list[dict[str, object]]: ...
    def delete_document(self, doc_id: str) -> bool: ...
    def search_candidates(
        self, roles: frozenset[str], question: str, query_vec: tuple[float, ...], limit: int
    ) -> list[DocumentChunk]:
        """Chunks the roles may read that are worth ranking: nearest vectors plus full-text matches."""
        ...


class EmbeddingPort(Protocol):
    @property
    def dimension(self) -> int: ...
    def embed(self, text: str) -> tuple[float, ...]: ...
    def embed_many(self, texts: list[str]) -> list[tuple[float, ...]]: ...


class RerankerPort(Protocol):
    def score(self, question: str, passages: list[str]) -> list[float]: ...


class LLMSynthesizerPort(Protocol):
    def synthesize(self, question: str, chunks: list[ScoredChunk]) -> str: ...


class AuthTokenPort(Protocol):
    def issue_token(self, user_id: str, roles: list[str], ttl_seconds: int = 3600, *, demo: bool = False) -> str: ...
    def verify_token(self, token: str) -> AuthContext: ...
