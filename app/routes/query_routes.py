# No `from __future__ import annotations` here: FastAPI must resolve the local
# `Auth` alias at definition time, and postponed annotations would hide it.
from typing import Annotated, Any

from fastapi import APIRouter, Body, Depends

from app.routes.deps import make_auth_dependency
from app.services.ports import AuthContext, AuthTokenPort
from app.services.rag_service import RAGService


def create_query_router(service: RAGService, auth_port: AuthTokenPort) -> APIRouter:
    router = APIRouter(prefix="/api", tags=["rag"])
    Auth = Annotated[AuthContext, Depends(make_auth_dependency(auth_port))]

    @router.post("/query")
    def query_knowledge_base(payload: Annotated[Any, Body()], auth: Auth) -> dict[str, Any]:
        return service.answer_question(auth, payload)

    return router
