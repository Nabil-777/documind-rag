# DocuMind RAG

[![CI](https://github.com/Nabil-777/documind-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/Nabil-777/documind-rag/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Hexagonal-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-pgvector%20%2B%20tsvector-4169E1?logo=postgresql&logoColor=white)](https://github.com/pgvector/pgvector)
[![License: MIT](https://img.shields.io/badge/License-MIT-00BABC.svg)](LICENSE)

**[Live demo](https://documind-rag-yt6h.onrender.com)** (free hosting: the first load can take about a minute). Ask *"How much extra money can the bosses share this year?"* as Admin, then as Employee.

**RBAC-scoped RAG engine with hybrid retrieval and an evaluation harness**, built with **Python, FastAPI, PostgreSQL (`pgvector` + `tsvector`, local or [Neon](https://neon.tech)) and a hexagonal (ports & adapters) architecture**.

What it does: every chunk carries the roles allowed to read it, the store filters by role *before* anything is ranked, retrieval fuses BM25 and vector similarity, answers cite their chunks inline, and the engine refuses when the evidence is weak instead of guessing. A CI eval measures all of this, including where it falls short.

---

## Architecture (Hexagonal / Ports & Adapters)

```mermaid
flowchart LR
    Client["Web console / API client"] -->|"Bearer JWT (HS256)"| Routes["FastAPI thin routes"]
    Routes --> Validators["Validators (mass-assignment & prompt-injection guard)"]
    Validators --> Services["Domain services (ingestion / hybrid ranking / RAG)"]
    Services -->|"typing.Protocol ports"| Store["PgVectorChunkStore (Postgres / Neon) or MemoryChunkStore"]
    Services -->|"typing.Protocol ports"| Emb["EmbeddingPort (hash, local ONNX model, or any OpenAI-style /embeddings API)"]
    Services -->|"typing.Protocol ports"| LLM["LLMSynthesizerPort (extractive or OpenAI-compatible LLM)"]
```

- **Dependency inversion:** `app/services/` and `app/validators/` import neither FastAPI nor SQL; `app/__init__.py` is the composition root.
- **RBAC before retrieval:** chunks are filtered in SQL (`allowed_roles && $roles`) before ranking or synthesis. An unauthorized document never reaches the ranker, the answer or the citations.
- **Hybrid retrieval in Postgres:** one query scopes by role, takes the nearest vectors (pgvector HNSW) and the best full-text matches (`tsvector` GIN), and returns their union. The service then fuses BM25 and cosine ranks (RRF).
- **Evidence-gated answers:** a chunk counts as evidence only when it covers enough of the question's IDF-weighted terms (`MIN_TERM_COVERAGE`) or is a strong vector match (`MIN_VECTOR_SCORE`). Otherwise the engine refuses.
- **Security:** constant-time HS256 JWT verification, a pattern-based prompt-injection screen (`422`; it catches common phrasings, not every attack), whitelisted input fields, parameterized SQL only, security headers, no stack traces on `500`.

---

## Evaluation

`python eval/run_eval.py` runs 30 questions over 8 role-scoped documents (`eval/dataset.json`) with the default offline hash embedder. Each question has a category:

| Category | What it checks | Queries | Score (hash embedder) | CI gate |
|---|---|---:|---:|---:|
| **Lexical** | the question shares key words with its source; Hit@5 | 15 | **100%** | ≥ 90% |
| **Paraphrase** | same question in other words; Hit@5 | 6 | **17%** | tracked |
| **RBAC isolation** | the answer exists but the role may not read it; correct refusal | 4 | **100%** | 100% |
| **Out of domain** | nothing relevant exists; correct refusal | 5 | **100%** | 100% |

Every answer given cites only retrieved chunks (`answered_citation_accuracy` = 100%, gated). P95 latency in memory is under 1 ms.

**Read these numbers honestly:**
- The hash embedder matches words and word stems, not meaning, so it misses paraphrases ("food each day on a work trip" never finds "meal allowance"). The 17% is the reason the neural embedding adapters exist; the next section measures the local one.
- `MIN_TERM_COVERAGE` and `MIN_VECTOR_SCORE` were tuned on this same dataset. On it, answerable questions cover at least 0.38 of their terms and refusals at most 0.31, a narrow margin. The held-out set below shows how far they carry over to new documents.
- Both datasets are small and hand-written. They catch regressions; they are not benchmarks.

### Neural embeddings on a held-out set

`eval/heldout.json` has 8 other documents and 40 questions. It was written before the neural model was run, and no threshold was tuned on it. The local model's `MIN_VECTOR_SCORE` (0.62) is the lowest value that kept every refusal correct on `dataset.json`.

| Held-out category | Queries | Hash embedder | Local model (`bge-small-en-v1.5`) |
|---|---:|---:|---:|
| Lexical, Hit@5 | 10 | 100% | 100% |
| **Paraphrase, Hit@5** | 15 | **0%** | **40%** |
| Correct refusals (RBAC + no answer in the documents) | 15 | 93% | 80% |

- **What improved:** questions that share no key words with their source went from never answered to answered 6 times out of 15.
- **What it cost:** the engine answered 3 questions it should have refused, against 1 before. It cited documents the user is allowed to read but that do not contain the answer. Role filtering happens before ranking, so no restricted document was returned.
- **Why not more:** one cosine cut-off cannot separate a good paraphrase from a related question with no answer; their scores overlap (`python eval/run_eval.py --sweep`).

### Reranker on a second held-out set

`eval/heldout_v2.json` has 8 more documents and 50 questions, written before the reranker was run. 8 of its 12 questions with no answer are close to the documents' subjects on purpose, so refusing is harder than in the first set. Once the first held-out set had been reported above, it was used together with `dataset.json` to choose `MIN_RERANK_SCORE` (-9); the second set was scored once, after that choice.

| Second held-out set | Queries | Hash | Local model | Local model + reranker |
|---|---:|---:|---:|---:|
| Lexical, Hit@5 | 10 | 100% | 100% | 100% |
| **Paraphrase, Hit@5** | 20 | 0% | 30% | **55%** |
| Correct refusals (RBAC + no answer) | 20 | 70% | 70% | 65% |
| p95 latency (laptop CPU) | 50 | <1 ms | 22 ms | 325 ms |

- **What improved:** 11 of 20 paraphrases answered instead of 6.
- **What it cost:** one more wrong answer among the 20 questions to refuse, and about 0.3 s per question. No restricted document was cited: the reranker only receives chunks the role may read.
- **What did not work:** letting the reranker alone decide when to answer. It ordered the chunks well on the two earlier sets (right document first for 20 of 21 paraphrases, 14 without it) but gave low scores to correct answers worded differently, so paraphrase Hit@5 fell. It now sets the order and can add evidence, but cannot veto.
- **Still weak:** half of the questions with no answer in the documents get a related passage instead of a refusal. Checking the answer against the passage with an LLM is the next thing to try.

---

## Quickstart

### 1. Local, no external services
```bash
pip install -r requirements.txt pytest
pytest -v                      # pgvector tests skip unless TEST_DATABASE_URL is set
python3 eval/run_eval.py
uvicorn app.main:app --reload --port 8000
# http://localhost:8000       interactive RBAC console
# http://localhost:8000/docs  OpenAPI docs
```

### 2. Interactive demo console (`GET /`)
With `DEMO_MODE=true`, the app seeds 4 role-scoped documents (HR policy, JWT runbook, security playbook, admin-only bonus pool) and serves a console where you can:
- switch between signed demo tokens (`admin`, `engineer`, `employee`) and watch restricted documents disappear;
- run one-click scenarios: grounded citations, RBAC refusal, out-of-domain refusal, `422` prompt-injection block;
- add documents as text or **PDF upload** and inspect per-chunk RRF, BM25 and vector scores.

Demo tokens carry a `demo` claim. With a persistent store (`STORAGE_BACKEND=pgvector`), `DEMO_READ_ONLY` defaults to `true`: demo tokens can read and query but cannot ingest or delete, so a public demo cannot be wiped. `DEMO_MODE=false` removes the `/api/demo/*` endpoints.

### 3. Postgres with Docker
```bash
cp .env.example .env
docker compose up --build      # postgres (pgvector) -> migrate + seed -> api on :8000
```

### 4. Neon (serverless Postgres)
1. Create a Neon project and copy the **pooled** connection string (`...-pooler...neon.tech/...?sslmode=require`).
2. Pick the embeddings you will run with (the vector column size is fixed at creation), then create the schema and seed:
   ```bash
   export DATABASE_URL='postgresql://...neon.tech/neondb?sslmode=require'
   export JWT_SECRET="$(openssl rand -base64 48)"
   export EMBEDDING_DIM=128            # or e.g. 768 with EMBEDDING_PROVIDER=openai
   python scripts/migrate.py --seed
   ```
   Changing `EMBEDDING_DIM` later means re-creating `document_chunks` and re-ingesting; the migration refuses a mismatch.

### 5. Deploy on Vercel
Import the repository in Vercel (`api/index.py` is the entrypoint, `vercel.json` routes everything to it) and set:

| Variable | Value |
|---|---|
| `JWT_SECRET` | 32+ random characters (**required**: a Vercel deployment runs as `APP_ENV=production`) |
| `STORAGE_BACKEND` | `pgvector` (or leave unset for an in-memory demo that resets on cold starts) |
| `DATABASE_URL` | the Neon pooled connection string |
| `EMBEDDING_*`, `MIN_*` | same values used when migrating and evaluating |
| `DEMO_MODE` | `true` for the public console (read-only with Neon), `false` to turn it off |

### 6. Neural embeddings and reranking
**Local, no API key.** Runs on CPU and text never leaves the machine. The first start downloads the model (about 67 MB); vectors have 384 dimensions.
```bash
pip install -r requirements-local.txt
EMBEDDING_PROVIDER=local uvicorn app.main:app --port 8000
EMBEDDING_PROVIDER=local python eval/run_eval.py --dataset eval/heldout.json
```
Add `RERANKER=local` to rerank the best 20 candidates with `ms-marco-MiniLM-L-6-v2` (about 91 MB, downloaded on first start).

With pgvector, create the schema with the same provider: the column size is fixed at creation.

**Hosted.** Any OpenAI-style `/embeddings` endpoint works. The adapter sends `dimensions` so vectors match `EMBEDDING_DIM`, batches 64 texts per call, and returns `503` if the service is down or returns the wrong size.
```bash
EMBEDDING_PROVIDER=openai EMBEDDING_API_KEY=... \
EMBEDDING_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai \
EMBEDDING_MODEL=gemini-embedding-001 EMBEDDING_DIM=768 \
python eval/run_eval.py        # then tune MIN_VECTOR_SCORE / MIN_TERM_COVERAGE
```

### 7. Free public demo on Render
`render.yaml` deploys `Dockerfile.demo`: both models baked in, sample documents in memory, demo tokens that cannot add or delete documents. In Render choose **New > Blueprint** and select the repository; `JWT_SECRET` is generated there. To try it locally with the same limits:
```bash
docker build -f Dockerfile.demo -t documind-demo .
docker run --rm --memory 512m --cpus 0.1 -p 8000:8000 -e JWT_SECRET="$(openssl rand -hex 32)" documind-demo
```
Under those limits on a laptop it started in 14 s, peaked at about 370 MB and answered in about 1 s; five questions at once took 6 to 7 s. The free plan sleeps after 15 minutes without traffic, so the first visit is slower.

---

## API

- `GET /` — interactive RBAC console
- `GET /api/health` — storage, embedding and demo configuration
- `POST /api/documents` — chunk, embed and index a role-scoped text document (`admin` / `manager` / `engineer`)
- `POST /api/documents/upload` — same for a PDF (multipart: `file`, optional `title`, `allowed_roles`, `doc_id`; 10 MB, 300 pages); page numbers are kept for citations
- `GET /api/documents` — documents the caller's roles may read
- `DELETE /api/documents/{doc_id}` — delete a document and its chunks (`admin`)
- `POST /api/query` — hybrid retrieval with inline `[chunk_id]` citations, or a refusal when evidence is weak

---

## Author
**Nabil Baghoughi** — Software Engineer (1337 / 42 Network · B.Sc. SMI)  
Portfolio: [nabilbaghoughi.tech](https://nabilbaghoughi.tech/) · GitHub: [github.com/Nabil-777](https://github.com/Nabil-777)
