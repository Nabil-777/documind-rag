# DocuMind RAG

**Production-Grade, RBAC-Scoped Enterprise RAG & Evaluation Engine** built with **Python, FastAPI, PostgreSQL (`pgvector` + `tsvector`), Redis, and Hexagonal Architecture (Ports & Adapters)**.

Designed to demonstrate production AI engineering beyond simple LLM wrappers: strict tenant/role isolation before retrieval, hybrid BM25 + semantic vector Reciprocal Rank Fusion (RRF), zero-hallucination citation grounding with confidence refusal, prompt-injection defense, and an automated CI evaluation harness.

---

## Architecture (Hexagonal / Ports & Adapters)

```mermaid
flowchart LR
    Client["Client / Next.js UI"] -->|"Bearer JWT (HS256)"| Routes["FastAPI Thin Routes"]
    Routes --> Validators["Pure Validators (Mass-Assignment & Prompt-Injection Guard)"]
    Validators --> Services["Domain Services (Ingestion / Hybrid RRF / RAG)"]
    Services -->|"typing.Protocol Ports"| Store["PgVectorChunkStore (PostgreSQL 16 + HNSW + GIN) / MemoryStore"]
    Services -->|"typing.Protocol Ports"| Emb["EmbeddingPort (Deterministic / OpenAI)"]
    Services -->|"typing.Protocol Ports"| LLM["LLMSynthesizerPort (Grounded Extractive / Groq / OpenAI)"]
```

### Engineering Highlights
- **Strict Dependency Inversion (`typing.Protocol`):** `app/services/` and `app/validators/` have **zero** FastAPI or SQL imports; `app/__init__.py` is the single Composition Root.
- **RBAC-Enforced Retrieval:** Every document chunk is scoped by `allowed_roles` (`admin`, `manager`, `engineer`, `employee`, `public`) and filtered in SQL (`allowed_roles && %s::text[]`) *before* ranking or LLM synthesis.
- **Hybrid Search + RRF:** Combines BM25 lexical matching (`tsvector` GIN) and cosine vector similarity (`pgvector` HNSW) with Reciprocal Rank Fusion and calibrated confidence thresholds so out-of-domain or unauthorized queries cleanly refuse instead of hallucinating.
- **Security by Default:** Constant-time HS256 JWT verification, prompt-injection & RBAC-bypass validator (`422`), mass-assignment whitelisting, 100% parameterized raw SQL (`%s`), defensive HTTP headers, and zero stack-trace leakage on `500`.

---

## Automated RAG Evaluation Benchmark

Run live via `python3 eval/run_eval.py` and enforced as a CI regression gate in `.github/workflows/ci.yml`:

| Metric | Measured Result | CI Gate |
|---|---:|---:|
| **Retrieval Hit@5** | `100.0%` (`1.00`) | `>= 90%` |
| **Mean Reciprocal Rank (MRR)** | `100.0%` (`1.00`) | `>= 85%` |
| **Inline Citation Accuracy** | `100.0%` (`1.00`) | `100%` |
| **Unanswerable Refusal & RBAC Isolation** | `100.0%` (`1.00`) | `100%` |
| **Term Grounding Rate** | `85.7%` (`0.857`) | Tracked |
| **P95 End-to-End Latency (in-memory)** | `0.33 ms` | `< 100 ms` |

---

## Quickstart

### 1. Local Development, Interactive UI & Tests (Zero external services needed)
```bash
pip install -r requirements.txt pytest
pytest -v
python3 eval/run_eval.py
uvicorn app.main:app --reload --port 8000
# Open http://localhost:8000 for the interactive RBAC RAG Console
# Open http://localhost:8000/docs for Swagger / OpenAPI docs
```

### 2. Interactive Demo Console (`GET /`)
In development/demo mode (`DEMO_MODE=true`), DocuMind pre-seeds 4 role-scoped enterprise documents (`HR Policy`, `JWT Rotation Runbook`, `Security Playbook`, and `Admin-Only Executive Bonus Pool`) and serves a zero-build Web UI at `/` where you can:
- Switch live between signed HS256 JWT roles (`Admin`, `Engineer`, `Employee`) and watch unauthorized documents disappear immediately.
- Run one-click scenarios for **Grounded Citations**, **RBAC Isolation Refusal**, **Out-of-Domain Refusal**, and **422 Prompt-Injection Blocking**.
- Ingest new role-scoped documents (`Admin`/`Engineer`) and inspect per-chunk `RRF`, `BM25`, and `Vector` scores.

*(Set `APP_ENV=production` and `DEMO_MODE=false` to disable `/api/demo/*` endpoints completely in production.)*

### 3. Full Production Stack (PostgreSQL 16 + `pgvector` + Redis + FastAPI)
```bash
cp .env.example .env
docker compose up --build
```

### 4. API Endpoints
- `GET /` — Interactive RBAC RAG Web Console
- `GET /api/health` — Service & storage backend health check
- `POST /api/documents` — Chunk, embed, and index an RBAC-scoped document (`admin`/`manager`/`engineer`)
- `GET /api/documents` — List documents authorized for the caller's JWT roles
- `DELETE /api/documents/{doc_id}` — Delete document & cascade chunks (`admin` only)
- `POST /api/query` — Hybrid BM25 + Vector RRF retrieval with strict inline `[chunk_id]` citations and automatic low-confidence refusal

---

## Author
**Nabil Baghoughi** — Software Engineer (1337 / 42 Network · B.Sc. SMI)  
Portfolio: [nabilbaghoughi.tech](https://nabilbaghoughi.tech/) · GitHub: [github.com/Nabil-777](https://github.com/Nabil-777)
