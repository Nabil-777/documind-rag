import io
import json
import urllib.error

import pytest
from fastapi.testclient import TestClient

from app import create_app
from app.adapters.embedder import OpenAICompatibleEmbedder
from app.config import AppConfig
from app.errors.exceptions import UpstreamServiceError


def _config(**overrides) -> AppConfig:
    base = {
        "env": "test", "storage_backend": "memory", "database_url": "",
        "jwt_secret": "test-secret-key-at-least-32-bytes-long!!", "allowed_origins": ("http://localhost:8000",),
        "embedding_dim": 128, "min_relevance_score": 0.18, "llm_provider": "extractive",
        "llm_api_key": "", "llm_base_url": "", "llm_model": "",
    }
    return AppConfig(**{**base, **overrides})


def _pdf(pages: list[str]) -> bytes:
    """A minimal valid PDF with one line of Helvetica text per page."""
    objs = ["<< /Type /Catalog /Pages 2 0 R >>", None, "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    kids = []
    for text in pages:
        stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
        objs.append(f"<< /Length {len(stream)} >>\nstream\n{stream.decode()}\nendstream")
        objs.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                    f"/Resources << /Font << /F1 3 0 R >> >> /Contents {len(objs)} 0 R >>")
        kids.append(f"{len(objs)} 0 R")
    objs[1] = f"<< /Type /Pages /Kids [{' '.join(kids)}] /Count {len(kids)} >>"
    out, offsets = io.BytesIO(), []
    out.write(b"%PDF-1.4\n")
    for i, body in enumerate(objs, start=1):
        offsets.append(out.tell())
        out.write(f"{i} 0 obj\n{body}\nendobj\n".encode())
    xref = out.tell()
    out.write(f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode())
    for off in offsets:
        out.write(f"{off:010d} 00000 n \n".encode())
    out.write(f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode())
    return out.getvalue()


def test_demo_tokens_are_read_only_when_configured():
    client = TestClient(create_app(_config(demo_mode=True, demo_read_only=True)))
    tok = client.post("/api/demo/token", json={"role": "admin"}).json()
    assert tok["read_only"] is True
    h = {"Authorization": f"Bearer {tok['token']}"}
    assert client.delete("/api/documents/exec-comp-2026", headers=h).status_code == 403
    r = client.post("/api/documents", headers=h, json={"title": "Spam", "content": "Demo users must not write here."})
    assert r.status_code == 403
    # Reading still works
    assert client.get("/api/documents", headers=h).json()["count"] == 4


def test_real_tokens_can_still_write_when_demo_is_read_only():
    app = create_app(_config(demo_mode=True, demo_read_only=True))
    client = TestClient(app)
    h = {"Authorization": f"Bearer {app.state.auth_port.issue_token('ops', ['admin'])}"}
    assert client.delete("/api/documents/exec-comp-2026", headers=h).status_code == 200


def test_pdf_upload_keeps_page_numbers_and_roles():
    app = create_app(_config())
    client = TestClient(app)
    eng = {"Authorization": f"Bearer {app.state.auth_port.issue_token('eng', ['engineer'])}"}
    emp = {"Authorization": f"Bearer {app.state.auth_port.issue_token('emp', ['employee'])}"}
    pdf = _pdf(["Onboarding checklist for new laptops.", "Kafka consumers retry failed events 5 times."])
    r = client.post(
        "/api/documents/upload", headers=eng,
        files={"file": ("kafka-runbook.pdf", pdf, "application/pdf")},
        data={"allowed_roles": "engineer", "doc_id": "kafka-runbook"},
    )
    assert r.status_code == 201, r.text
    assert r.json()["pages"] == 2
    assert r.json()["title"] == "kafka-runbook"

    ans = client.post("/api/query", headers=eng, json={"question": "How many times do Kafka consumers retry?"}).json()
    assert ans["grounded"] is True
    assert ans["citations"][0]["page"] == 2
    assert client.post("/api/query", headers=emp, json={"question": "How many times do Kafka consumers retry?"}).json()["grounded"] is False


def test_pdf_upload_title_falls_back_when_file_name_is_too_short():
    app = create_app(_config())
    client = TestClient(app)
    eng = {"Authorization": f"Bearer {app.state.auth_port.issue_token('eng', ['engineer'])}"}
    r = client.post("/api/documents/upload", headers=eng, data={"title": "  "},
                    files={"file": ("t.pdf", _pdf(["Some page text long enough."]), "application/pdf")})
    assert r.status_code == 201, r.text
    assert r.json()["title"] == "Uploaded PDF"


def test_empty_pages_keep_later_page_numbers():
    from app.services.chunking_service import chunk_document

    assert [page for page, _ in chunk_document("Cover page text.\f\fBackups run every 6 hours.")] == [1, 3]


def test_pdf_upload_rejects_non_pdf():
    app = create_app(_config())
    client = TestClient(app)
    eng = {"Authorization": f"Bearer {app.state.auth_port.issue_token('eng', ['engineer'])}"}
    r = client.post("/api/documents/upload", headers=eng, files={"file": ("notes.pdf", b"just text", "application/pdf")})
    assert r.status_code == 400
    assert r.json()["error"]["message"] == "File is not a PDF"


class _FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_openai_compatible_embedder_batches_and_checks_dimensions(monkeypatch):
    calls = []

    def fake_urlopen(req, timeout):
        body = json.loads(req.data)
        calls.append(body)
        data = [{"index": i, "embedding": [3.0, 4.0]} for i in range(len(body["input"]))]
        return _FakeResponse(json.dumps({"data": data}).encode())

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    emb = OpenAICompatibleEmbedder(api_key="k", base_url="https://example.test/v1", model="m", dimension=2)
    vecs = emb.embed_many([f"t{i}" for i in range(70)])
    assert len(vecs) == 70
    assert vecs[0] == (0.6, 0.8)  # normalized
    assert [len(c["input"]) for c in calls] == [64, 6]
    assert calls[0]["dimensions"] == 2

    wrong = OpenAICompatibleEmbedder(api_key="k", base_url="https://example.test/v1", model="m", dimension=3)
    with pytest.raises(UpstreamServiceError, match="EMBEDDING_DIM=3"):
        wrong.embed("x")


def test_embedding_outage_returns_503(monkeypatch):
    def down(req, timeout):
        raise urllib.error.URLError("connection refused")

    monkeypatch.setattr("urllib.request.urlopen", down)
    app = create_app(_config(), embedder=OpenAICompatibleEmbedder(api_key="k", base_url="https://x.test", model="m", dimension=128))
    client = TestClient(app)
    h = {"Authorization": f"Bearer {app.state.auth_port.issue_token('eng', ['engineer'])}"}
    r = client.post("/api/query", headers=h, json={"question": "How do backups work?"})
    assert r.status_code == 503
    assert r.json()["error"]["code"] == "UPSTREAM_UNAVAILABLE"


def test_config_requires_an_embedding_key_for_the_api_provider(monkeypatch):
    monkeypatch.setenv("EMBEDDING_PROVIDER", "openai")
    monkeypatch.delenv("EMBEDDING_API_KEY", raising=False)
    with pytest.raises(ValueError, match="EMBEDDING_API_KEY"):
        AppConfig.from_env()
