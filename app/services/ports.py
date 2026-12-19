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


@dataclass(frozen=True)
class AuthContext:
    user_id: str
    roles: frozenset[str]


class ChunkStorePort(Protocol):
    def upsert_document_chunks(self, doc_id: str, chunks: list[DocumentChunk]) -> int: ...
    def list_documents(self, roles: frozenset[str]) -> list[dict[str, object]]: ...
    def delete_document(self, doc_id: str) -> bool: ...
    def fetch_authorized_chunks(self, roles: frozenset[str]) -> list[DocumentChunk]: ...


class EmbeddingPort(Protocol):
    @property
    def dimension(self) -> int: ...
    def embed(self, text: str) -> tuple[float, ...]: ...


class LLMSynthesizerPort(Protocol):
    def synthesize(self, question: str, chunks: list[ScoredChunk]) -> str: ...


class AuthTokenPort(Protocol):
    def issue_token(self, user_id: str, roles: list[str], ttl_seconds: int = 3600) -> str: ...
    def verify_token(self, token: str) -> AuthContext: ...
