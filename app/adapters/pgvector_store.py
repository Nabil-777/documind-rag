from __future__ import annotations

import json
import psycopg

from app.services.ports import DocumentChunk


class PgVectorChunkStore:
    """Raw parameterized PostgreSQL + pgvector + tsvector adapter (no ORM)."""

    def __init__(self, database_url: str) -> None:
        self._database_url = database_url

    def _connect(self) -> psycopg.Connection:
        return psycopg.connect(self._database_url)

    def upsert_document_chunks(self, doc_id: str, chunks: list[DocumentChunk]) -> int:
        if not chunks:
            return 0
        head = chunks[0]
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO documents (doc_id, title, allowed_roles, metadata)
                    VALUES (%s, %s, %s, %s::jsonb)
                    ON CONFLICT (doc_id) DO UPDATE
                    SET title = EXCLUDED.title,
                        allowed_roles = EXCLUDED.allowed_roles,
                        metadata = EXCLUDED.metadata,
                        updated_at = NOW()
                    """,
                    (doc_id, head.title, list(head.allowed_roles), json.dumps(head.metadata)),
                )
                cur.execute("DELETE FROM document_chunks WHERE doc_id = %s", (doc_id,))
                for c in chunks:
                    vec_lit = "[" + ",".join(f"{v:.6f}" for v in c.embedding) + "]"
                    cur.execute(
                        """
                        INSERT INTO document_chunks
                            (chunk_id, doc_id, title, page, content, allowed_roles, embedding, tsv)
                        VALUES
                            (%s, %s, %s, %s, %s, %s, %s::vector, to_tsvector('english', %s))
                        """,
                        (c.chunk_id, c.doc_id, c.title, c.page, c.content,
                         list(c.allowed_roles), vec_lit, f"{c.title} {c.content}"),
                    )
            conn.commit()
        return len(chunks)

    def list_documents(self, roles: frozenset[str]) -> list[dict[str, object]]:
        is_admin = "admin" in roles
        role_list = sorted(roles | {"public"})
        with self._connect() as conn:
            with conn.cursor() as cur:
                if is_admin:
                    cur.execute(
                        """
                        SELECT d.doc_id, d.title, COUNT(c.chunk_id), d.allowed_roles, d.metadata
                        FROM documents d
                        LEFT JOIN document_chunks c ON c.doc_id = d.doc_id
                        GROUP BY d.doc_id ORDER BY d.updated_at DESC
                        """
                    )
                else:
                    cur.execute(
                        """
                        SELECT d.doc_id, d.title, COUNT(c.chunk_id), d.allowed_roles, d.metadata
                        FROM documents d
                        LEFT JOIN document_chunks c ON c.doc_id = d.doc_id
                        WHERE d.allowed_roles && %s::text[]
                        GROUP BY d.doc_id ORDER BY d.updated_at DESC
                        """,
                        (role_list,),
                    )
                rows = cur.fetchall()
        return [
            {"doc_id": r[0], "title": r[1], "chunks": int(r[2]), "allowed_roles": list(r[3]), "metadata": r[4] or {}}
            for r in rows
        ]

    def delete_document(self, doc_id: str) -> bool:
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM documents WHERE doc_id = %s", (doc_id,))
                deleted = cur.rowcount > 0
            conn.commit()
        return deleted

    def fetch_authorized_chunks(self, roles: frozenset[str]) -> list[DocumentChunk]:
        is_admin = "admin" in roles
        role_list = sorted(roles | {"public"})
        with self._connect() as conn:
            with conn.cursor() as cur:
                if is_admin:
                    cur.execute(
                        "SELECT chunk_id, doc_id, title, page, content, allowed_roles, embedding::text "
                        "FROM document_chunks"
                    )
                else:
                    cur.execute(
                        "SELECT chunk_id, doc_id, title, page, content, allowed_roles, embedding::text "
                        "FROM document_chunks WHERE allowed_roles && %s::text[]",
                        (role_list,),
                    )
                rows = cur.fetchall()
        out: list[DocumentChunk] = []
        for r in rows:
            vec = tuple(float(x) for x in r[6].strip("[]").split(",") if x)
            out.append(
                DocumentChunk(
                    chunk_id=r[0], doc_id=r[1], title=r[2], page=int(r[3]),
                    content=r[4], allowed_roles=tuple(r[5]), embedding=vec,
                )
            )
        return out
