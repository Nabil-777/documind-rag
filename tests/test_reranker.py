import pytest

from app import create_app
from app.adapters.embedder import DeterministicHashEmbedder
from app.adapters.llm_adapter import GroundedExtractiveSynthesizer
from app.adapters.memory_store import MemoryChunkStore
from app.adapters.reranker import LocalCrossEncoderReranker
from app.config import AppConfig
from app.services.ingestion_service import IngestionService
from app.services.ports import AuthContext
from app.services.rag_service import RAGService

ADMIN = AuthContext(user_id="a", roles=frozenset({"admin"}))
EMPLOYEE = AuthContext(user_id="e", roles=frozenset({"employee"}))


class KeywordReranker:
    """Gives 5 to passages with the keyword and -5 to the rest; remembers what it was shown."""

    def __init__(self, keyword: str) -> None:
        self.keyword = keyword
        self.seen: list[str] = []

    def score(self, question, passages):
        self.seen += passages
        return [5.0 if self.keyword in p else -5.0 for p in passages]


def _rag(reranker):
    store, emb = MemoryChunkStore(), DeterministicHashEmbedder(dimension=128)
    ingest = IngestionService(store, emb)
    for doc_id, roles, text in [
        ("proxy", ["employee", "admin"], "Nginx terminates TLS for every microservice."),
        ("parking", ["employee", "admin"], "The parking garage opens at 07:00 every weekday."),
        ("salaries", ["admin"], "Nginx team salaries range from 20,000 to 30,000 MAD."),
    ]:
        ingest.ingest_document(ADMIN, {"doc_id": doc_id, "title": doc_id, "allowed_roles": roles, "content": text})
    return RAGService(store, emb, GroundedExtractiveSynthesizer(), reranker=reranker, min_rerank_score=0.0)


def test_reranker_decides_the_order():
    # The question shares its words with "parking", but the reranker prefers "proxy"
    res = _rag(KeywordReranker("terminates")).answer_question(ADMIN, {"question": "When does the parking garage open?"})
    assert [c["doc_id"] for c in res["citations"]] == ["proxy", "parking"]
    assert res["citations"][0]["rerank"] == 5.0


def test_high_rerank_score_is_evidence_without_shared_words():
    question = {"question": "Who handles encrypted browser traffic?"}
    assert _rag(None).answer_question(ADMIN, question)["grounded"] is False
    res = _rag(KeywordReranker("terminates")).answer_question(ADMIN, question)
    assert [c["doc_id"] for c in res["citations"]] == ["proxy"]


def test_low_rerank_scores_do_not_veto_a_strong_word_match():
    res = _rag(KeywordReranker("nothing")).answer_question(ADMIN, {"question": "When does the parking garage open?"})
    assert res["citations"][0]["doc_id"] == "parking"


def test_no_evidence_still_refuses():
    res = _rag(KeywordReranker("nothing")).answer_question(ADMIN, {"question": "Who handles encrypted browser traffic?"})
    assert res["grounded"] is False


def test_reranker_never_sees_restricted_chunks():
    reranker = KeywordReranker("salaries")
    res = _rag(reranker).answer_question(EMPLOYEE, {"question": "What are the Nginx team salaries?"})
    assert res["grounded"] is False
    assert reranker.seen
    assert not any("20,000" in p for p in reranker.seen)


def test_cross_encoder_scores_keep_their_order():
    class Backend:
        def rerank(self, question, passages):
            return [-8, 0, 3]

    reranker = LocalCrossEncoderReranker(model="fake", backend=Backend())
    assert reranker.score("q", ["a", "b", "c"]) == [-8.0, 0.0, 3.0]
    assert reranker.score("q", []) == []


def test_reranker_is_off_by_default_and_unknown_values_fail(monkeypatch):
    monkeypatch.delenv("RERANKER", raising=False)
    assert AppConfig.from_env().reranker == "none"
    assert create_app().state.rag_service._reranker is None
    monkeypatch.setenv("RERANKER", "magic")
    with pytest.raises(ValueError, match="RERANKER"):
        AppConfig.from_env()
