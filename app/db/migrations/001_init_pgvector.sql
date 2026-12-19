-- DocuMind RAG Schema (PostgreSQL 16 + pgvector + Full-Text Search + RBAC)
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
    doc_id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    allowed_roles TEXT[] NOT NULL DEFAULT ARRAY['public']::TEXT[],
    metadata JSONB NOT NULL DEFAULT '{}'::JSONB,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS document_chunks (
    chunk_id TEXT PRIMARY KEY,
    doc_id TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    title TEXT NOT NULL,
    page INTEGER NOT NULL CHECK (page >= 1),
    content TEXT NOT NULL,
    allowed_roles TEXT[] NOT NULL DEFAULT ARRAY['public']::TEXT[],
    embedding vector(128) NOT NULL,
    tsv tsvector NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_chunks_doc_id ON document_chunks (doc_id);
CREATE INDEX IF NOT EXISTS idx_chunks_roles_gin ON document_chunks USING GIN (allowed_roles);
CREATE INDEX IF NOT EXISTS idx_chunks_tsv_gin ON document_chunks USING GIN (tsv);
CREATE INDEX IF NOT EXISTS idx_chunks_embedding_hnsw ON document_chunks USING hnsw (embedding vector_cosine_ops);
