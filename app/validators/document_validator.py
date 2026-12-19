from __future__ import annotations

import re
from typing import Any

from app.errors.exceptions import ValidationError

VALID_ROLES = frozenset({"admin", "manager", "engineer", "employee", "public"})
DOC_ID_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{1,63}$")
MAX_CONTENT_CHARS = 250_000


def _normalize_roles(raw_roles: Any) -> tuple[str, ...]:
    if raw_roles is None:
        return ("public",)
    if not isinstance(raw_roles, list) or not raw_roles:
        raise ValidationError("allowed_roles must be a non-empty list of role strings")
    cleaned: list[str] = []
    for role in raw_roles:
        if not isinstance(role, str) or role.strip().lower() not in VALID_ROLES:
            raise ValidationError(f"Unsupported role in allowed_roles: {role!r}")
        norm = role.strip().lower()
        if norm not in cleaned:
            cleaned.append(norm)
    return tuple(cleaned)


def validate_document_payload(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValidationError("Request body must be a JSON object")

    title = str(payload.get("title", "")).strip()
    if len(title) < 2 or len(title) > 160:
        raise ValidationError("title must be between 2 and 160 characters")

    content = str(payload.get("content", "")).strip()
    if len(content) < 20 or len(content) > MAX_CONTENT_CHARS:
        raise ValidationError(f"content must be between 20 and {MAX_CONTENT_CHARS} characters")

    raw_doc_id = payload.get("doc_id")
    doc_id = str(raw_doc_id).strip() if raw_doc_id is not None else ""
    if doc_id and not DOC_ID_RE.match(doc_id):
        raise ValidationError("doc_id must be 2-64 alphanumeric, dot, underscore, or dash chars")

    raw_meta = payload.get("metadata") or {}
    if not isinstance(raw_meta, dict) or len(raw_meta) > 12:
        raise ValidationError("metadata must be a dict with at most 12 string entries")
    safe_meta = {str(k)[:40]: str(v)[:200] for k, v in raw_meta.items()}

    # Return strictly whitelisted fields (mass-assignment protection)
    return {
        "doc_id": doc_id or None,
        "title": title,
        "content": content,
        "allowed_roles": _normalize_roles(payload.get("allowed_roles")),
        "metadata": safe_meta,
    }
