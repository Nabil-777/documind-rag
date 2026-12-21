"""Create the DocuMind schema on PostgreSQL (local, Docker or Neon) and optionally seed the demo documents.

    DATABASE_URL=postgresql://...  EMBEDDING_DIM=768  python scripts/migrate.py [--seed]

The vector column takes EMBEDDING_DIM, so set it (and the embedding provider) to
the values the app will run with before the first ingestion.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app import create_app
from app.adapters.pgvector_store import PgVectorChunkStore
from app.config import AppConfig
from app.routes.ui_routes import seed_demo_documents


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", action="store_true", help="also ingest the 4 role-scoped demo documents")
    args = parser.parse_args()

    os.environ["STORAGE_BACKEND"] = "pgvector"
    cfg = AppConfig.from_env()
    PgVectorChunkStore(cfg.database_url).ensure_schema(cfg.embedding_dim)
    print(f"Schema ready (vector({cfg.embedding_dim}), embeddings: {cfg.embedding_provider})")

    if args.seed:
        app = create_app(cfg)
        seeded = seed_demo_documents(app.state.ingestion_service)
        print(f"Seeded {seeded} demo document(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
