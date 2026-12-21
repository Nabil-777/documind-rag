from __future__ import annotations

import uuid
from typing import Any

from app.errors.exceptions import ForbiddenError, NotFoundError
from app.services.chunking_service import chunk_document
from app.services.ports import AuthContext, ChunkStorePort, DocumentChunk, EmbeddingPort
from app.validators.document_validator import validate_document_payload

INGEST_ALLOWED_ROLES = frozenset({"admin", "manager", "engineer"})


class IngestionService:
    def __init__(self, store: ChunkStorePort, embedder: EmbeddingPort, *, demo_read_only: bool = False) -> None:
        self._store = store
        self._embedder = embedder
        self._demo_read_only = demo_read_only

    def _refuse_demo_writes(self, auth: AuthContext) -> None:
        if auth.is_demo and self._demo_read_only:
            raise ForbiddenError("The public demo is read-only: demo tokens cannot ingest or delete documents")

    def ingest_document(self, auth: AuthContext, raw_payload: Any) -> dict[str, Any]:
        self._refuse_demo_writes(auth)
        if not (auth.roles & INGEST_ALLOWED_ROLES):
            raise ForbiddenError("Only admin, manager, or engineer roles may ingest documents")

        data = validate_document_payload(raw_payload)
        doc_id = data["doc_id"] or f"doc_{uuid.uuid4().hex[:12]}"
        parts = chunk_document(data["content"])

        vectors = self._embedder.embed_many([f"{data['title']} {text}" for _, text in parts])
        chunks: list[DocumentChunk] = []
        for idx, ((page, text), vec) in enumerate(zip(parts, vectors, strict=True), start=1):
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{doc_id}#p{page}_c{idx}",
                    doc_id=doc_id,
                    title=data["title"],
                    page=page,
                    content=text,
                    allowed_roles=data["allowed_roles"],
                    embedding=vec,
                    metadata=data["metadata"],
                )
            )

        stored = self._store.upsert_document_chunks(doc_id, chunks)
        return {
            "doc_id": doc_id,
            "title": data["title"],
            "chunks_indexed": stored,
            "allowed_roles": list(data["allowed_roles"]),
        }

    def list_documents(self, auth: AuthContext) -> list[dict[str, object]]:
        return self._store.list_documents(auth.roles)

    def delete_document(self, auth: AuthContext, doc_id: str) -> None:
        self._refuse_demo_writes(auth)
        if "admin" not in auth.roles:
            raise ForbiddenError("Only admin role may delete documents")
        if not self._store.delete_document(doc_id):
            raise NotFoundError(f"Document not found: {doc_id}")
