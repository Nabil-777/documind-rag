from __future__ import annotations

import os

# Enable interactive demo mode on serverless demo deployments unless explicitly turned off
os.environ.setdefault("DEMO_MODE", "true")
os.environ.setdefault("STORAGE_BACKEND", "memory")

from app import create_app

app = create_app()
