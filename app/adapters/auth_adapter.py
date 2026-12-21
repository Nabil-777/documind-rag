from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time

from app.errors.exceptions import AuthenticationError
from app.services.ports import AuthContext


def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64url_decode(data: str) -> bytes:
    padding = "=" * (-len(data) % 4)
    return base64.urlsafe_b64decode(data + padding)


class HmacJwtAuthAdapter:
    """Zero-dependency HS256 JWT issuer & constant-time verifier for RBAC AuthContext."""

    def __init__(self, secret: str) -> None:
        self._secret = secret.encode("utf-8")

    def issue_token(self, user_id: str, roles: list[str], ttl_seconds: int = 3600, *, demo: bool = False) -> str:
        header = _b64url_encode(json.dumps({"alg": "HS256", "typ": "JWT"}, separators=(",", ":")).encode("utf-8"))
        now = int(time.time())
        claims = {"sub": user_id, "roles": [r.lower() for r in roles], "iat": now, "exp": now + ttl_seconds}
        if demo:
            claims["demo"] = True
        payload = _b64url_encode(json.dumps(claims, separators=(",", ":")).encode("utf-8"))
        signing_input = f"{header}.{payload}".encode("ascii")
        sig = _b64url_encode(hmac.new(self._secret, signing_input, hashlib.sha256).digest())
        return f"{header}.{payload}.{sig}"

    def verify_token(self, token: str) -> AuthContext:
        parts = token.strip().split(".")
        if len(parts) != 3:
            raise AuthenticationError("Malformed bearer token")
        header_b64, payload_b64, sig_b64 = parts
        signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
        expected_sig = _b64url_encode(hmac.new(self._secret, signing_input, hashlib.sha256).digest())
        if not hmac.compare_digest(sig_b64, expected_sig):
            raise AuthenticationError("Invalid bearer token signature")

        try:
            claims = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
        except Exception as exc:
            raise AuthenticationError("Invalid token payload") from exc

        if int(claims.get("exp", 0)) < int(time.time()):
            raise AuthenticationError("Bearer token has expired")
        sub = str(claims.get("sub", "")).strip()
        raw_roles = claims.get("roles")
        if not sub or not isinstance(raw_roles, list) or not raw_roles:
            raise AuthenticationError("Token missing subject or roles")
        return AuthContext(
            user_id=sub,
            roles=frozenset(str(r).lower() for r in raw_roles),
            is_demo=claims.get("demo") is True,
        )
