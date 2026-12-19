from __future__ import annotations

import uuid
from typing import Any

from app.errors.exceptions import ForbiddenError, NotFoundError
from app.services.chunking_service import chunk_document
from app.services.ports import AuthContext, ChunkStorePort, DocumentChunk, EmbeddingPort
from app.validators.document_validator import validate_document_payload

INGEST_ALLOWED_ROLES = frozenset({"admin", "manager", "engineer"})


class IngestionService:
    def __init__(self, store: ChunkStorePort, embedder: EmbeddingPort) -> None:
        self._store = store
        self._embedder = embedder

    def ingest_document(self, auth: AuthContext, raw_payload: Any) -> dict[str, Any]:
        if not (auth.roles & INGEST_ALLOWED_ROLES):
            raise ForbiddenError("Only admin, manager, or engineer roles may ingest documents")

        data = validate_document_payload(raw_payload)
        doc_id = data["doc_id"] or f"doc_{uuid.uuid4().hex[:12]}"
        parts = chunk_document(data["content"])

        chunks: list[DocumentChunk] = []
        for idx, (page, text) in enumerate(parts, start=1):
            vec = self._embedder.embed(f"{data['title']} {text}")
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
        if "admin" not in auth.roles:
            raise ForbiddenError("Only admin role may delete documents")
        if not self._store.delete_document(doc_id):
            raise NotFoundError(f"Document not found: {doc_id}")
