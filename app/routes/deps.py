from __future__ import annotations

from fastapi import Header

from app.errors.exceptions import AuthenticationError
from app.services.ports import AuthContext, AuthTokenPort


def make_auth_dependency(auth_port: AuthTokenPort):
    def get_current_auth(authorization: str | None = Header(default=None)) -> AuthContext:
        if not authorization or not authorization.lower().startswith("bearer "):
            raise AuthenticationError("Missing Bearer token in Authorization header")
        token = authorization[7:].strip()
        if not token:
            raise AuthenticationError("Empty Bearer token")
        return auth_port.verify_token(token)

    return get_current_auth
