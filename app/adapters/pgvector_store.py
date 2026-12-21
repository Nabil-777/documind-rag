from __future__ import annotations

import json
from pathlib import Path

import psycopg

from app.services.hybrid_search import tokenize
from app.services.ports import DocumentChunk

MIGRATION_SQL = Path(__file__).resolve().parent.parent / "db" / "migrations" / "001_init_pgvector.sql"

# Scope first (RBAC), then take the nearest vectors (HNSW) and the best full-text
# matches (GIN on tsv) and return their union for hybrid ranking in Python.
CANDIDATES_SQL = """
WITH scoped AS (
    SELECT chunk_id, embedding, tsv FROM document_chunks
    WHERE %(is_admin)s OR allowed_roles && %(roles)s::text[]
),
nearest AS (
    SELECT chunk_id FROM scoped ORDER BY embedding <=> %(vec)s::vector LIMIT %(limit)s
),
lexical AS (
    SELECT chunk_id FROM scoped
    WHERE %(tsq)s <> '' AND tsv @@ to_tsquery('english', %(tsq)s)
    ORDER BY ts_rank_cd(tsv, to_tsquery('english', %(tsq)s)) DESC
    LIMIT %(limit)s
)
SELECT chunk_id, doc_id, title, page, content, allowed_roles, embedding::text
FROM document_chunks
WHERE chunk_id IN (SELECT chunk_id FROM nearest UNION SELECT chunk_id FROM lexical)
"""


def _vector_literal(vec: tuple[float, ...]) -> str:
    return "[" + ",".join(f"{v:.6f}" for v in vec) + "]"


def _or_tsquery(question: str) -> str:
    # Any query word may match (to_tsquery would otherwise AND them). tokenize keeps
    # only [a-z0-9] words, so no tsquery operator can reach the parser.
    return " | ".join(dict.fromkeys(tokenize(question)))


class PgVectorChunkStore:
    """Raw parameterized PostgreSQL + pgvector + tsvector adapter (no ORM). Works with Neon."""

    def __init__(self, database_url: str) -> None:
        self._database_url = database_url

    def _connect(self) -> psycopg.Connection:
        return psycopg.connect(self._database_url)

    def ensure_schema(self, dimension: int) -> None:
        """Create the extension, tables and indexes with a vector column of `dimension`."""
        sql = MIGRATION_SQL.read_text(encoding="utf-8").replace("vector(128)", f"vector({int(dimension)})")
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(sql)
            cur.execute(
                "SELECT atttypmod FROM pg_attribute "
                "WHERE attrelid = 'document_chunks'::regclass AND attname = 'embedding'"
            )
            row = cur.fetchone()
            conn.commit()
        if row and row[0] != dimension:
            raise ValueError(
                f"document_chunks.embedding is vector({row[0]}) but EMBEDDING_DIM={dimension}; "
                "re-create the table (and re-ingest) to change dimensions"
            )

    def upsert_document_chunks(self, doc_id: str, chunks: list[DocumentChunk]) -> int:
        if not chunks:
            return 0
        head = chunks[0]
        with self._connect() as conn, conn.cursor() as cur:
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
            cur.executemany(
                """
                INSERT INTO document_chunks
                    (chunk_id, doc_id, title, page, content, allowed_roles, embedding, tsv)
                VALUES
                    (%s, %s, %s, %s, %s, %s, %s::vector, to_tsvector('english', %s))
                """,
                [
                    (c.chunk_id, c.doc_id, c.title, c.page, c.content,
                     list(c.allowed_roles), _vector_literal(c.embedding), f"{c.title} {c.content}")
                    for c in chunks
                ],
            )
            conn.commit()
        return len(chunks)

    def list_documents(self, roles: frozenset[str]) -> list[dict[str, object]]:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT d.doc_id, d.title, COUNT(c.chunk_id), d.allowed_roles, d.metadata
                FROM documents d
                LEFT JOIN document_chunks c ON c.doc_id = d.doc_id
                WHERE %s OR d.allowed_roles && %s::text[]
                GROUP BY d.doc_id ORDER BY d.updated_at DESC
                """,
                ("admin" in roles, sorted(roles | {"public"})),
            )
            rows = cur.fetchall()
        return [
            {"doc_id": r[0], "title": r[1], "chunks": int(r[2]), "allowed_roles": list(r[3]), "metadata": r[4] or {}}
            for r in rows
        ]

    def delete_document(self, doc_id: str) -> bool:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute("DELETE FROM documents WHERE doc_id = %s", (doc_id,))
            deleted = cur.rowcount > 0
            conn.commit()
        return deleted

    def search_candidates(
        self, roles: frozenset[str], question: str, query_vec: tuple[float, ...], limit: int
    ) -> list[DocumentChunk]:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                CANDIDATES_SQL,
                {
                    "is_admin": "admin" in roles,
                    "roles": sorted(roles | {"public"}),
                    "vec": _vector_literal(query_vec),
                    "tsq": _or_tsquery(question),
                    "limit": limit,
                },
            )
            rows = cur.fetchall()
        return [
            DocumentChunk(
                chunk_id=r[0], doc_id=r[1], title=r[2], page=int(r[3]), content=r[4],
                allowed_roles=tuple(r[5]),
                embedding=tuple(float(x) for x in r[6].strip("[]").split(",") if x),
            )
            for r in rows
        ]
