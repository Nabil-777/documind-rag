"""Integration tests for the PostgreSQL + pgvector store. They run when TEST_DATABASE_URL
points at a database with the vector extension (CI starts one); otherwise they skip."""
import os
import uuid

import psycopg
import pytest

from app.adapters.embedder import DeterministicHashEmbedder
from app.adapters.llm_adapter import GroundedExtractiveSynthesizer
from app.adapters.pgvector_store import PgVectorChunkStore, _or_tsquery
from app.services.ingestion_service import IngestionService
from app.services.ports import AuthContext
from app.services.rag_service import RAGService

DB_URL = os.getenv("TEST_DATABASE_URL", "")
pytestmark = pytest.mark.skipif(not DB_URL, reason="TEST_DATABASE_URL not set")

ADMIN = AuthContext(user_id="t-admin", roles=frozenset({"admin"}))
EMPLOYEE = AuthContext(user_id="t-emp", roles=frozenset({"employee"}))
ENGINEER = AuthContext(user_id="t-eng", roles=frozenset({"engineer"}))


@pytest.fixture
def services():
    store = PgVectorChunkStore(DB_URL)
    store.ensure_schema(128)
    emb = DeterministicHashEmbedder(dimension=128)
    prefix = f"t{uuid.uuid4().hex[:8]}"
    yield prefix, store, IngestionService(store, emb), RAGService(store, emb, GroundedExtractiveSynthesizer())
    with psycopg.connect(DB_URL) as conn:
        conn.execute("DELETE FROM documents WHERE doc_id LIKE %s", (f"{prefix}%",))


def test_rbac_is_enforced_in_sql(services):
    prefix, store, ingest, rag = services
    ingest.ingest_document(ADMIN, {
        "doc_id": f"{prefix}-pay", "title": "Executive Salaries", "allowed_roles": ["admin"],
        "content": "The CTO compensation package is 310,000 EUR base salary with board bonus.",
    })
    q = "What is the CTO compensation package?"
    assert all(c.doc_id != f"{prefix}-pay" for c in store.search_candidates(EMPLOYEE.roles, q, (0.0,) * 128, 50))
    emp = rag.answer_question(EMPLOYEE, {"question": q})
    assert "310,000" not in emp["answer"]
    adm = rag.answer_question(ADMIN, {"question": q})
    assert adm["grounded"] is True
    assert adm["citations"][0]["doc_id"] == f"{prefix}-pay"


def test_reingest_replaces_chunks_and_delete_cascades(services):
    prefix, store, ingest, rag = services
    doc = {"doc_id": f"{prefix}-pg", "title": "PostgreSQL Runbook", "allowed_roles": ["engineer"],
           "content": "Backups run every 6 hours with point in time recovery enabled."}
    ingest.ingest_document(ENGINEER, doc)
    ingest.ingest_document(ENGINEER, {**doc, "content": "Backups run every 2 hours with point in time recovery."})
    res = rag.answer_question(ENGINEER, {"question": "How often do backups run?"})
    assert "2 hours" in res["answer"]
    assert "6 hours" not in res["answer"]
    ingest.delete_document(ADMIN, f"{prefix}-pg")
    assert all(d["doc_id"] != f"{prefix}-pg" for d in store.list_documents(ADMIN.roles))


def test_schema_refuses_a_different_vector_size(services):
    _, store, _, _ = services
    with pytest.raises(ValueError, match="EMBEDDING_DIM"):
        store.ensure_schema(768)


def test_tsquery_only_carries_plain_words():
    assert _or_tsquery("What's the P1 SLA? (ab & cd) | !ef:* <-> gh") == "p1 | sla | ab | cd | ef | gh"
