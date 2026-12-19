from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Body, Depends

from app.services.ingestion_service import IngestionService
from app.services.ports import AuthContext, AuthTokenPort
from app.routes.deps import make_auth_dependency


def create_document_router(service: IngestionService, auth_port: AuthTokenPort) -> APIRouter:
    router = APIRouter(prefix="/api/documents", tags=["documents"])
    get_auth = make_auth_dependency(auth_port)

    @router.post("", status_code=201)
    def ingest(payload: Any = Body(...), auth: AuthContext = Depends(get_auth)) -> dict[str, Any]:
        return service.ingest_document(auth, payload)

    @router.get("")
    def list_docs(auth: AuthContext = Depends(get_auth)) -> dict[str, Any]:
        docs = service.list_documents(auth)
        return {"documents": docs, "count": len(docs)}

    @router.delete("/{doc_id}", status_code=200)
    def delete_doc(doc_id: str, auth: AuthContext = Depends(get_auth)) -> dict[str, str]:
        service.delete_document(auth, doc_id)
        return {"deleted": doc_id}

    return router
