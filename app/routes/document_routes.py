# No `from __future__ import annotations` here: FastAPI must resolve the local
# `Auth` alias at definition time, and postponed annotations would hide it.
from collections.abc import Callable
from typing import Annotated, Any

from fastapi import APIRouter, Body, Depends, File, Form, UploadFile

from app.errors.exceptions import ValidationError
from app.routes.deps import make_auth_dependency
from app.services.ingestion_service import IngestionService
from app.services.ports import AuthContext, AuthTokenPort


def create_document_router(
    service: IngestionService,
    auth_port: AuthTokenPort,
    extract_pdf_text: Callable[[bytes], str],
    *,
    max_upload_bytes: int,
) -> APIRouter:
    router = APIRouter(prefix="/api/documents", tags=["documents"])
    Auth = Annotated[AuthContext, Depends(make_auth_dependency(auth_port))]

    @router.post("", status_code=201)
    def ingest(payload: Annotated[Any, Body()], auth: Auth) -> dict[str, Any]:
        return service.ingest_document(auth, payload)

    @router.post("/upload", status_code=201)
    async def upload_pdf(
        auth: Auth,
        file: Annotated[UploadFile, File(description="PDF document")],
        title: Annotated[str | None, Form()] = None,
        allowed_roles: Annotated[str, Form(description="Comma-separated roles, e.g. engineer,admin")] = "public",
        doc_id: Annotated[str | None, Form()] = None,
    ) -> dict[str, Any]:
        # Read one byte past the limit so an oversized upload is refused without loading it all
        data = await file.read(max_upload_bytes + 1)
        if len(data) > max_upload_bytes:
            raise ValidationError(f"Upload must be at most {max_upload_bytes // (1024 * 1024)} MB")
        content = extract_pdf_text(data)
        stem = (file.filename or "").rsplit(".", 1)[0].strip()
        default_title = stem if len(stem) >= 2 else "Uploaded PDF"
        payload = {
            "title": ((title or "").strip() or default_title)[:160],
            "content": content,
            "allowed_roles": [r.strip() for r in allowed_roles.split(",") if r.strip()],
            "metadata": {"source": "pdf-upload", "filename": (file.filename or "")[:200]},
        }
        if doc_id:
            payload["doc_id"] = doc_id
        result = service.ingest_document(auth, payload)
        result["pages"] = content.count("\f") + 1
        return result

    @router.get("")
    def list_docs(auth: Auth) -> dict[str, Any]:
        docs = service.list_documents(auth)
        return {"documents": docs, "count": len(docs)}

    @router.delete("/{doc_id}", status_code=200)
    def delete_doc(doc_id: str, auth: Auth) -> dict[str, str]:
        service.delete_document(auth, doc_id)
        return {"deleted": doc_id}

    return router
