from __future__ import annotations

from fastapi import FastAPI

from app.adapters.auth_adapter import HmacJwtAuthAdapter
from app.adapters.embedder import build_embedder
from app.adapters.llm_adapter import (
    GroundedExtractiveSynthesizer,
    OpenAICompatibleSynthesizer,
)
from app.adapters.memory_store import MemoryChunkStore
from app.adapters.pdf_extractor import MAX_PDF_BYTES, extract_pdf_text
from app.adapters.pgvector_store import PgVectorChunkStore
from app.adapters.reranker import LocalCrossEncoderReranker
from app.config import AppConfig
from app.http.error_handlers import register_error_handlers
from app.http.middleware import register_middleware
from app.routes.document_routes import create_document_router
from app.routes.health_routes import create_health_router
from app.routes.query_routes import create_query_router
from app.routes.ui_routes import create_ui_router, seed_demo_documents
from app.services.ingestion_service import IngestionService
from app.services.ports import (
    ChunkStorePort,
    EmbeddingPort,
    LLMSynthesizerPort,
    RerankerPort,
)
from app.services.rag_service import RAGService


def create_app(
    config: AppConfig | None = None,
    *,
    store: ChunkStorePort | None = None,
    embedder: EmbeddingPort | None = None,
    synthesizer: LLMSynthesizerPort | None = None,
    reranker: RerankerPort | None = None,
) -> FastAPI:
    cfg = config or AppConfig.from_env()
    chunk_store = store or (
        PgVectorChunkStore(cfg.database_url) if cfg.storage_backend == "pgvector" else MemoryChunkStore()
    )
    emb = embedder or build_embedder(
        cfg.embedding_provider,
        api_key=cfg.embedding_api_key,
        base_url=cfg.embedding_base_url,
        model=cfg.embedding_model,
        dimension=cfg.embedding_dim,
    )
    extractive = GroundedExtractiveSynthesizer()
    synth = synthesizer or (
        OpenAICompatibleSynthesizer(
            api_key=cfg.llm_api_key, base_url=cfg.llm_base_url, model=cfg.llm_model, fallback=extractive
        )
        if cfg.llm_provider == "openai"
        else extractive
    )
    auth_port = HmacJwtAuthAdapter(cfg.jwt_secret)

    ingestion_svc = IngestionService(chunk_store, emb, demo_read_only=cfg.demo_read_only)
    rag_svc = RAGService(
        chunk_store, emb, synth,
        min_relevance_score=cfg.min_relevance_score,
        min_vector_score=cfg.min_vector_score,
        min_term_coverage=cfg.min_term_coverage,
        reranker=reranker or (LocalCrossEncoderReranker(model=cfg.reranker_model) if cfg.reranker == "local" else None),
        min_rerank_score=cfg.min_rerank_score,
    )

    app = FastAPI(title="DocuMind RAG", version="1.0.0")
    app.state.auth_port = auth_port
    app.state.ingestion_service = ingestion_svc
    app.state.rag_service = rag_svc

    register_middleware(app, cfg)
    register_error_handlers(app)
    app.include_router(create_ui_router(cfg, ingestion_svc, auth_port))
    app.include_router(create_health_router(cfg))
    app.include_router(
        create_document_router(ingestion_svc, auth_port, extract_pdf_text, max_upload_bytes=MAX_PDF_BYTES)
    )
    app.include_router(create_query_router(rag_svc, auth_port))

    if cfg.demo_mode and cfg.storage_backend == "memory":
        seed_demo_documents(ingestion_svc)

    return app
