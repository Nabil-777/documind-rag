from __future__ import annotations

from fastapi import APIRouter

from app.config import AppConfig


def create_health_router(config: AppConfig) -> APIRouter:
    router = APIRouter(prefix="/api", tags=["health"])

    @router.get("/health")
    def health() -> dict[str, str]:
        return {
            "status": "ok",
            "service": "documind-rag",
            "storage": config.storage_backend,
            "llm_provider": config.llm_provider,
            "embedding_provider": config.embedding_provider,
            "demo_mode": str(config.demo_mode).lower(),
            "demo_read_only": str(config.demo_read_only).lower(),
        }

    return router
