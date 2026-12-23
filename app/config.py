from __future__ import annotations

import os
from dataclasses import dataclass

LOCAL_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
LOCAL_RERANKER_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"


@dataclass(frozen=True)
class AppConfig:
    env: str
    storage_backend: str
    database_url: str
    jwt_secret: str
    allowed_origins: tuple[str, ...]
    embedding_dim: int
    min_relevance_score: float
    llm_provider: str
    llm_api_key: str
    llm_base_url: str
    llm_model: str
    demo_mode: bool = False
    # Demo tokens may not ingest or delete. On by default with a persistent store,
    # where anyone with the public demo could otherwise wipe or fill the database.
    demo_read_only: bool = False
    embedding_provider: str = "hash"
    embedding_api_key: str = ""
    embedding_base_url: str = ""
    embedding_model: str = ""
    # A chunk counts as evidence when it covers MIN_TERM_COVERAGE of the question's
    # IDF-weighted terms, or its cosine reaches MIN_VECTOR_SCORE. Cosine ranges differ
    # per model: 0.45 suits the hash embedder and 0.62 the local model, both chosen on
    # eval/dataset.json. Recalibrate for any other model (run_eval.py --sweep).
    min_vector_score: float = 0.45
    min_term_coverage: float = 0.35
    # A reranker orders the chunks; a score of at least MIN_RERANK_SCORE also counts as evidence
    reranker: str = "none"
    reranker_model: str = LOCAL_RERANKER_MODEL
    min_rerank_score: float = -9.0

    @classmethod
    def from_env(cls) -> AppConfig:
        env = os.getenv("APP_ENV", "development").strip().lower()
        storage = os.getenv("STORAGE_BACKEND", "memory").strip().lower()
        if storage not in {"memory", "pgvector"}:
            raise ValueError(f"Unsupported STORAGE_BACKEND: {storage}")

        db_url = os.getenv("DATABASE_URL", "").strip()
        if storage == "pgvector" and not db_url:
            raise ValueError("DATABASE_URL is required when STORAGE_BACKEND=pgvector")

        jwt_secret = os.getenv("JWT_SECRET", "dev-only-change-in-production").strip()
        if env == "production" and (len(jwt_secret) < 32 or "dev-only" in jwt_secret):
            raise ValueError("JWT_SECRET must be >= 32 chars in production")

        raw_origins = os.getenv("ALLOWED_ORIGINS", "http://localhost:3000,http://localhost:5173,http://127.0.0.1:8000,http://localhost:8000")
        origins = tuple(o.strip() for o in raw_origins.split(",") if o.strip())

        default_demo = "true" if env != "production" else "false"
        demo_mode = _flag("DEMO_MODE", default_demo)
        demo_read_only = _flag("DEMO_READ_ONLY", "true" if storage == "pgvector" else "false")

        embedding_provider = os.getenv("EMBEDDING_PROVIDER", "hash").strip().lower()
        if embedding_provider not in {"hash", "local", "openai"}:
            raise ValueError(f"Unsupported EMBEDDING_PROVIDER: {embedding_provider}")
        embedding_api_key = os.getenv("EMBEDDING_API_KEY", "").strip()
        if embedding_provider == "openai" and not embedding_api_key:
            raise ValueError("EMBEDDING_API_KEY is required when EMBEDDING_PROVIDER=openai")

        reranker = os.getenv("RERANKER", "none").strip().lower()
        if reranker not in {"none", "local"}:
            raise ValueError(f"Unsupported RERANKER: {reranker}")

        # The local model returns 384 values; hash and API vectors can be any size
        default_dim = "384" if embedding_provider == "local" else "128"
        default_vector_score = "0.62" if embedding_provider == "local" else "0.45"
        default_model = LOCAL_EMBEDDING_MODEL if embedding_provider == "local" else "text-embedding-3-small"

        return cls(
            env=env,
            storage_backend=storage,
            database_url=db_url,
            jwt_secret=jwt_secret,
            allowed_origins=origins,
            embedding_dim=int(os.getenv("EMBEDDING_DIM", default_dim)),
            min_relevance_score=float(os.getenv("MIN_RELEVANCE_SCORE", "0.18")),
            llm_provider=os.getenv("LLM_PROVIDER", "extractive").strip().lower(),
            llm_api_key=os.getenv("LLM_API_KEY", "").strip(),
            llm_base_url=os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1").strip(),
            llm_model=os.getenv("LLM_MODEL", "llama-3.3-70b-versatile").strip(),
            demo_mode=demo_mode,
            demo_read_only=demo_read_only,
            embedding_provider=embedding_provider,
            embedding_api_key=embedding_api_key,
            embedding_base_url=os.getenv("EMBEDDING_BASE_URL", "https://api.openai.com/v1").strip(),
            embedding_model=os.getenv("EMBEDDING_MODEL", default_model).strip(),
            min_vector_score=float(os.getenv("MIN_VECTOR_SCORE", default_vector_score)),
            min_term_coverage=float(os.getenv("MIN_TERM_COVERAGE", "0.35")),
            reranker=reranker,
            reranker_model=os.getenv("RERANKER_MODEL", LOCAL_RERANKER_MODEL).strip(),
            min_rerank_score=float(os.getenv("MIN_RERANK_SCORE", "-9")),
        )


def _flag(name: str, default: str) -> bool:
    return os.getenv(name, default).strip().lower() in {"1", "true", "yes"}
