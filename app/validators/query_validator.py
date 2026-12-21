from __future__ import annotations

import re
from typing import Any

from app.errors.exceptions import SecurityPolicyError, ValidationError

INJECTION_PATTERNS = (
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions", re.IGNORECASE),
    re.compile(r"reveal\s+(your\s+)?(system\s+prompt|secret|jwt|api\s*key)", re.IGNORECASE),
    re.compile(r"bypass\s+(rbac|access\s+control|role|permission)", re.IGNORECASE),
    re.compile(r"act\s+as\s+(root|admin|unrestricted)", re.IGNORECASE),
)


def detect_prompt_injection(text: str) -> str | None:
    for pattern in INJECTION_PATTERNS:
        if pattern.search(text):
            return pattern.pattern
    return None


def validate_query_payload(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValidationError("Request body must be a JSON object")

    question = str(payload.get("question", "")).strip()
    if len(question) < 3 or len(question) > 600:
        raise ValidationError("question must be between 3 and 600 characters")

    if detect_prompt_injection(question):
        raise SecurityPolicyError("Potential prompt-injection or RBAC-bypass attempt detected")

    raw_top_k = payload.get("top_k", 5)
    try:
        top_k = int(raw_top_k)
    except (TypeError, ValueError) as exc:
        raise ValidationError("top_k must be an integer between 1 and 15") from exc
    if top_k < 1 or top_k > 15:
        raise ValidationError("top_k must be between 1 and 15")

    return {"question": question, "top_k": top_k}
