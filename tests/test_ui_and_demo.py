from fastapi.testclient import TestClient

from app import create_app
from app.config import AppConfig


def _make_demo_client(*, demo_mode: bool) -> TestClient:
    cfg = AppConfig(
        env="test",
        storage_backend="memory",
        database_url="",
        jwt_secret="test-secret-key-at-least-32-bytes-long!!",
        allowed_origins=("http://localhost:8000",),
        embedding_dim=128,
        min_relevance_score=0.18,
        llm_provider="extractive",
        llm_api_key="",
        llm_base_url="",
        llm_model="",
        demo_mode=demo_mode,
    )
    return TestClient(create_app(cfg))


def test_root_serves_interactive_ui():
    client = _make_demo_client(demo_mode=True)
    r = client.get("/")
    assert r.status_code == 200
    assert "text/html" in r.headers["content-type"]
    assert "DocuMind RAG" in r.text
    assert "/api/demo/token" in r.text


def test_demo_token_and_seeded_rbac_isolation():
    client = _make_demo_client(demo_mode=True)

    adm_tok = client.post("/api/demo/token", json={"role": "admin"}).json()["token"]
    emp_tok = client.post("/api/demo/token", json={"role": "employee"}).json()["token"]

    adm_docs = client.get("/api/documents", headers={"Authorization": f"Bearer {adm_tok}"}).json()
    emp_docs = client.get("/api/documents", headers={"Authorization": f"Bearer {emp_tok}"}).json()
    assert adm_docs["count"] == 4
    assert emp_docs["count"] == 1

    # Admin sees confidential bonus pool; employee gets safe refusal
    q = {"question": "What is the 2026 Executive Bonus Pool?"}
    adm_ans = client.post("/api/query", headers={"Authorization": f"Bearer {adm_tok}"}, json=q).json()
    emp_ans = client.post("/api/query", headers={"Authorization": f"Bearer {emp_tok}"}, json=q).json()
    assert adm_ans["grounded"] is True
    assert "1,450,000" in adm_ans["answer"]
    assert emp_ans["grounded"] is False
    assert "1,450,000" not in emp_ans["answer"]


def test_demo_endpoints_disabled_when_demo_mode_false():
    client = _make_demo_client(demo_mode=False)
    r = client.post("/api/demo/token", json={"role": "admin"})
    assert r.status_code == 403
    r2 = client.post("/api/demo/seed")
    assert r2.status_code == 403
