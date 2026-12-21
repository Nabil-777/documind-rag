from __future__ import annotations

from app.services.ports import DocumentChunk


class MemoryChunkStore:
    """Thread-safe-enough local/test adapter implementing ChunkStorePort with strict RBAC filtering."""

    def __init__(self) -> None:
        self._docs: dict[str, list[DocumentChunk]] = {}

    def upsert_document_chunks(self, doc_id: str, chunks: list[DocumentChunk]) -> int:
        self._docs[doc_id] = list(chunks)
        return len(chunks)

    def _is_authorized(self, allowed_roles: tuple[str, ...], user_roles: frozenset[str]) -> bool:
        if "admin" in user_roles or "public" in allowed_roles:
            return True
        return bool(user_roles.intersection(allowed_roles))

    def list_documents(self, roles: frozenset[str]) -> list[dict[str, object]]:
        items: list[dict[str, object]] = []
        for doc_id, chunks in self._docs.items():
            if not chunks:
                continue
            head = chunks[0]
            if not self._is_authorized(head.allowed_roles, roles):
                continue
            items.append({
                "doc_id": doc_id,
                "title": head.title,
                "chunks": len(chunks),
                "allowed_roles": list(head.allowed_roles),
                "metadata": head.metadata,
            })
        return items

    def delete_document(self, doc_id: str) -> bool:
        return self._docs.pop(doc_id, None) is not None

    def search_candidates(
        self, roles: frozenset[str], question: str, query_vec: tuple[float, ...], limit: int
    ) -> list[DocumentChunk]:
        # In memory the corpus is small: every authorized chunk is a candidate
        return self.fetch_authorized_chunks(roles)

    def fetch_authorized_chunks(self, roles: frozenset[str]) -> list[DocumentChunk]:
        authorized: list[DocumentChunk] = []
        for chunks in self._docs.values():
            for chunk in chunks:
                if self._is_authorized(chunk.allowed_roles, roles):
                    authorized.append(chunk)
        return authorized
