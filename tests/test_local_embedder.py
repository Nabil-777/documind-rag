import pytest

from app.adapters.embedder import LocalNeuralEmbedder, build_embedder
from app.config import LOCAL_EMBEDDING_MODEL, AppConfig


class FakeModel:
    """Stands in for fastembed.TextEmbedding, so CI needs no model download."""

    def query_embed(self, text):
        yield [3.0, 4.0]

    def passage_embed(self, texts):
        for _ in texts:
            yield [0.0, 2.0]


def test_questions_and_passages_use_their_own_encoder_and_are_normalized():
    emb = LocalNeuralEmbedder(model="fake", dimension=2, backend=FakeModel())
    assert emb.embed("question") == pytest.approx((0.6, 0.8))
    assert emb.embed_many(["a", "b"]) == [(0.0, 1.0), (0.0, 1.0)]
    assert emb.embed_many([]) == []


def test_wrong_dimension_fails_at_startup():
    with pytest.raises(ValueError, match="EMBEDDING_DIM=128"):
        LocalNeuralEmbedder(model="fake", dimension=128, backend=FakeModel())


def test_local_provider_defaults(monkeypatch):
    monkeypatch.setenv("EMBEDDING_PROVIDER", "local")
    monkeypatch.delenv("EMBEDDING_DIM", raising=False)
    monkeypatch.delenv("EMBEDDING_MODEL", raising=False)
    monkeypatch.delenv("MIN_VECTOR_SCORE", raising=False)
    cfg = AppConfig.from_env()
    assert (cfg.embedding_dim, cfg.embedding_model, cfg.min_vector_score) == (384, LOCAL_EMBEDDING_MODEL, 0.62)


def test_hash_stays_the_default_provider(monkeypatch):
    for name in ("EMBEDDING_PROVIDER", "EMBEDDING_DIM"):
        monkeypatch.delenv(name, raising=False)
    cfg = AppConfig.from_env()
    assert build_embedder(cfg.embedding_provider, dimension=cfg.embedding_dim).dimension == 128
