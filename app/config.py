from __future__ import annotations

import os
from dataclasses import dataclass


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
        demo_mode = os.getenv("DEMO_MODE", default_demo).strip().lower() in {"1", "true", "yes"}

        return cls(
            env=env,
            storage_backend=storage,
            database_url=db_url,
            jwt_secret=jwt_secret,
            allowed_origins=origins,
            embedding_dim=int(os.getenv("EMBEDDING_DIM", "128")),
            min_relevance_score=float(os.getenv("MIN_RELEVANCE_SCORE", "0.18")),
            llm_provider=os.getenv("LLM_PROVIDER", "extractive").strip().lower(),
            llm_api_key=os.getenv("LLM_API_KEY", "").strip(),
            llm_base_url=os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1").strip(),
            llm_model=os.getenv("LLM_MODEL", "llama-3.3-70b-versatile").strip(),
            demo_mode=demo_mode,
        )
