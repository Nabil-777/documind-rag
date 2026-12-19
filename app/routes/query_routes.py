from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Body, Depends

from app.routes.deps import make_auth_dependency
from app.services.ports import AuthContext, AuthTokenPort
from app.services.rag_service import RAGService


def create_query_router(service: RAGService, auth_port: AuthTokenPort) -> APIRouter:
    router = APIRouter(prefix="/api", tags=["rag"])
    get_auth = make_auth_dependency(auth_port)

    @router.post("/query")
    def query_knowledge_base(payload: Any = Body(...), auth: AuthContext = Depends(get_auth)) -> dict[str, Any]:
        return service.answer_question(auth, payload)

    return router
