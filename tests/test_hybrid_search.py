from app.adapters.embedder import DeterministicHashEmbedder
from app.adapters.llm_adapter import GroundedExtractiveSynthesizer
from app.adapters.memory_store import MemoryChunkStore
from app.services.ingestion_service import IngestionService
from app.services.ports import AuthContext
from app.services.rag_service import RAGService


def _build_services():
    store = MemoryChunkStore()
    emb = DeterministicHashEmbedder(dimension=128)
    ingest = IngestionService(store, emb)
    rag = RAGService(store, emb, GroundedExtractiveSynthesizer(), min_relevance_score=0.18)
    return ingest, rag


def test_rbac_prevents_employee_from_retrieving_admin_only_chunks():
    ingest, rag = _build_services()
    admin = AuthContext(user_id="u-admin", roles=frozenset({"admin"}))
    employee = AuthContext(user_id="u-emp", roles=frozenset({"employee"}))

    ingest.ingest_document(admin, {
        "doc_id": "exec-pay",
        "title": "Executive Salaries",
        "allowed_roles": ["admin"],
        "content": "The CTO compensation package is 310,000 EUR base salary with board bonus.",
    })

    emp_res = rag.answer_question(employee, {"question": "What is the CTO compensation package?"})
    assert emp_res["grounded"] is False
    assert emp_res["citations"] == []
    assert "310,000" not in emp_res["answer"]

    adm_res = rag.answer_question(admin, {"question": "What is the CTO compensation package?"})
    assert adm_res["grounded"] is True
    assert "310,000" in adm_res["answer"]
    assert adm_res["citations"][0]["doc_id"] == "exec-pay"


def test_rag_refuses_unanswerable_out_of_domain_query():
    ingest, rag = _build_services()
    eng = AuthContext(user_id="u-eng", roles=frozenset({"engineer"}))

    ingest.ingest_document(eng, {
        "doc_id": "nginx-tls",
        "title": "Nginx TLS Config",
        "allowed_roles": ["engineer"],
        "content": "Nginx enforces TLS 1.3 only with HSTS headers enabled on port 443.",
    })

    res = rag.answer_question(eng, {"question": "How do you bake sourdough bread in an oven?"})
    assert res["grounded"] is False
    assert res["citations"] == []
