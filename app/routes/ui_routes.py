from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, Body
from fastapi.responses import HTMLResponse

from app.config import AppConfig
from app.errors.exceptions import ForbiddenError, ValidationError
from app.services.ingestion_service import IngestionService
from app.services.ports import AuthContext, AuthTokenPort

DEMO_ROLES = {"admin", "manager", "engineer", "employee"}

SAMPLE_DOCUMENTS: tuple[dict[str, Any], ...] = (
    {
        "doc_id": "hr-remote-policy",
        "title": "Hybrid & Remote Work Policy",
        "allowed_roles": ["public", "employee", "engineer", "manager", "admin"],
        "metadata": {"department": "HR", "classification": "Internal"},
        "content": (
            "All full-time employees and interns are eligible for hybrid work with up to 3 remote days per week. "
            "Core collaboration hours are 10:00 to 16:00 UTC+1. Equipment stipends of 5,000 MAD are reimbursed "
            "during onboarding after manager approval in the HR portal."
        ),
    },
    {
        "doc_id": "eng-auth-runbook",
        "title": "Authentication & JWT Key Rotation Runbook",
        "allowed_roles": ["engineer", "admin"],
        "metadata": {"department": "Engineering", "classification": "Engineering-Only"},
        "content": (
            "Production services authenticate via Keycloak OIDC and short-lived HS256/RS256 JWT tokens with a "
            "15-minute access TTL and 7-day refresh rotation. Signing keys are rotated every 90 days through "
            "the secrets vault using dual-key verification to guarantee zero downtime during rollouts."
        ),
    },
    {
        "doc_id": "sec-incident-playbook",
        "title": "Security Incident Response Playbook",
        "allowed_roles": ["engineer", "manager", "admin"],
        "metadata": {"department": "Security", "classification": "Restricted"},
        "content": (
            "Severity-1 security incidents require containment within 15 minutes and immediate revocation of "
            "compromised API keys and active OAuth sessions. All application logs must avoid storing raw "
            "credentials, PII, or bearer tokens, and every post-mortem must be filed within 48 hours."
        ),
    },
    {
        "doc_id": "exec-comp-2026",
        "title": "Executive Compensation & Q4 Bonus Pool",
        "allowed_roles": ["admin"],
        "metadata": {"department": "Executive", "classification": "Admin-Only Confidential"},
        "content": (
            "CONFIDENTIAL: The 2026 Executive Bonus Pool is capped at 1,450,000 EUR, distributed across "
            "C-level leadership based on annual ARR growth targets above 35 percent. Base executive salaries "
            "and equity refresh grants are reviewed exclusively by the Board Compensation Committee."
        ),
    },
)

UI_HTML_PATH = Path(__file__).resolve().parent.parent / "web" / "index.html"


def seed_demo_documents(ingestion_svc: IngestionService) -> int:
    admin_ctx = AuthContext(user_id="demo-seeder", roles=frozenset({"admin"}))
    existing_ids = {d["doc_id"] for d in ingestion_svc.list_documents(admin_ctx)}
    seeded = 0
    for doc in SAMPLE_DOCUMENTS:
        if doc["doc_id"] not in existing_ids:
            ingestion_svc.ingest_document(admin_ctx, doc)
            seeded += 1
    return seeded


def create_ui_router(
    config: AppConfig,
    ingestion_svc: IngestionService,
    auth_port: AuthTokenPort,
) -> APIRouter:
    router = APIRouter(tags=["ui-demo"])

    @router.get("/", response_class=HTMLResponse, include_in_schema=False)
    def serve_ui() -> HTMLResponse:
        html_content = UI_HTML_PATH.read_text(encoding="utf-8")
        return HTMLResponse(content=html_content)

    @router.post("/api/demo/token")
    def issue_demo_token(payload: Annotated[Any, Body()]) -> dict[str, Any]:
        if not config.demo_mode:
            raise ForbiddenError("Demo token endpoint is disabled in this environment")
        if not isinstance(payload, dict):
            raise ValidationError("Request body must be a JSON object")
        role = str(payload.get("role", "")).strip().lower()
        if role not in DEMO_ROLES:
            raise ValidationError(f"role must be one of: {', '.join(sorted(DEMO_ROLES))}")
        user_id = f"demo-{role}"
        token = auth_port.issue_token(user_id=user_id, roles=[role], ttl_seconds=3600, demo=True)
        return {
            "token": token,
            "user_id": user_id,
            "roles": [role],
            "expires_in": 3600,
            "read_only": config.demo_read_only,
        }

    @router.post("/api/demo/seed")
    def trigger_demo_seed() -> dict[str, Any]:
        if not config.demo_mode:
            raise ForbiddenError("Demo seeding is disabled in this environment")
        seeded = seed_demo_documents(ingestion_svc)
        return {"seeded": seeded, "total_sample_docs": len(SAMPLE_DOCUMENTS)}

    return router
