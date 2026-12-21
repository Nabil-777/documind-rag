from __future__ import annotations

import os

# Vercel entrypoint. A public deployment is production: JWT_SECRET must be set
# (>= 32 chars), or anyone could sign their own admin token with the dev default.
os.environ.setdefault("APP_ENV", "production")
# The interactive demo stays on unless DEMO_MODE=false. Its tokens are read-only
# whenever a persistent store (Neon) is configured.
os.environ.setdefault("DEMO_MODE", "true")
os.environ.setdefault("STORAGE_BACKEND", "memory")

from app import create_app  # noqa: E402

app = create_app()
