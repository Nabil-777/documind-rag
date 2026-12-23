from __future__ import annotations

import hashlib
import json
import math
import re
import urllib.error
import urllib.request
from typing import Any

from app.errors.exceptions import UpstreamServiceError

TOKEN_RE = re.compile(r"[a-z0-9]{2,}", re.IGNORECASE)


class DeterministicHashEmbedder:
    """Zero-dependency feature-hashing embedder (word unigrams + char 3-grams) for offline dev & CI.

    It matches shared words and word stems, not meaning: "salary" and "compensation"
    land far apart. Use LocalNeuralEmbedder or OpenAICompatibleEmbedder for semantic retrieval.
    """

    def __init__(self, dimension: int = 128) -> None:
        self._dim = dimension

    @property
    def dimension(self) -> int:
        return self._dim

    def _bucket_and_sign(self, feature: str) -> tuple[int, float]:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        val = int.from_bytes(digest, "big")
        bucket = val % self._dim
        sign = 1.0 if (val >> 63) == 0 else -1.0
        return bucket, sign

    def embed(self, text: str) -> tuple[float, ...]:
        vec = [0.0] * self._dim
        tokens = [t.lower() for t in TOKEN_RE.findall(text)]
        if not tokens:
            return tuple(vec)

        for tok in tokens:
            idx, sign = self._bucket_and_sign(f"w:{tok}")
            vec[idx] += 2.0 * sign
            # Character 3-grams capture morphological similarity (e.g., encrypt/encryption)
            padded = f"<{tok}>"
            for i in range(len(padded) - 2):
                g_idx, g_sign = self._bucket_and_sign(f"g:{padded[i:i+3]}")
                vec[g_idx] += 0.5 * g_sign

        norm = math.sqrt(sum(v * v for v in vec))
        if norm == 0.0:
            return tuple(vec)
        return tuple(round(v / norm, 6) for v in vec)

    def embed_many(self, texts: list[str]) -> list[tuple[float, ...]]:
        return [self.embed(t) for t in texts]


def _normalize(vec: list[float]) -> tuple[float, ...]:
    norm = math.sqrt(sum(v * v for v in vec))
    return tuple(v / norm for v in vec) if norm else tuple(vec)


class LocalNeuralEmbedder:
    """Neural embeddings on CPU through fastembed (ONNX): no API key, text stays on this machine.

    The model is downloaded once, on first start. Questions and passages are encoded
    differently because BGE-style models expect an instruction in front of a query,
    so embed() is for questions and embed_many() is for document chunks.
    """

    def __init__(self, *, model: str, dimension: int, backend: Any | None = None) -> None:
        if backend is None:
            try:
                from fastembed import TextEmbedding
            except ImportError as exc:
                raise RuntimeError(
                    "EMBEDDING_PROVIDER=local needs fastembed: pip install -r requirements-local.txt"
                ) from exc
            backend = TextEmbedding(model_name=model)
        self._backend = backend
        self._dim = dimension
        # Fail at startup, not on the first upload, when the model and the column disagree
        size = len(self.embed("dimension check"))
        if size != dimension:
            raise ValueError(f"{model} returns {size}-dimensional vectors but EMBEDDING_DIM={dimension}")

    @property
    def dimension(self) -> int:
        return self._dim

    def embed(self, text: str) -> tuple[float, ...]:
        return _normalize([float(x) for x in next(iter(self._backend.query_embed(text)))])

    def embed_many(self, texts: list[str]) -> list[tuple[float, ...]]:
        return [_normalize([float(x) for x in v]) for v in self._backend.passage_embed(texts)]


class OpenAICompatibleEmbedder:
    """Neural embeddings over any OpenAI-style /embeddings endpoint (OpenAI, Gemini, Jina, Mistral...).

    The vector size is pinned with the "dimensions" field so it always matches the
    pgvector column; an endpoint that ignores it is caught by the length check.
    """

    BATCH = 64

    def __init__(self, *, api_key: str, base_url: str, model: str, dimension: int, timeout: float = 20.0) -> None:
        self._api_key = api_key
        self._url = base_url.rstrip("/") + "/embeddings"
        self._model = model
        self._dim = dimension
        self._timeout = timeout

    @property
    def dimension(self) -> int:
        return self._dim

    def embed(self, text: str) -> tuple[float, ...]:
        return self.embed_many([text])[0]

    def embed_many(self, texts: list[str]) -> list[tuple[float, ...]]:
        out: list[tuple[float, ...]] = []
        for start in range(0, len(texts), self.BATCH):
            out.extend(self._request(texts[start:start + self.BATCH]))
        return out

    def _request(self, batch: list[str]) -> list[tuple[float, ...]]:
        payload = json.dumps({"model": self._model, "input": batch, "dimensions": self._dim}).encode("utf-8")
        req = urllib.request.Request(
            self._url,
            data=payload,
            headers={"Authorization": f"Bearer {self._api_key}", "Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=self._timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, ValueError) as exc:
            raise UpstreamServiceError("Embedding service is unavailable") from exc

        items = sorted(body.get("data", []), key=lambda d: d.get("index", 0))
        vectors = [item.get("embedding") or [] for item in items]
        if len(vectors) != len(batch) or any(len(v) != self._dim for v in vectors):
            raise UpstreamServiceError(
                f"Embedding service returned vectors that do not match EMBEDDING_DIM={self._dim}"
            )
        return [_normalize([float(x) for x in v]) for v in vectors]


def build_embedder(
    provider: str, *, dimension: int, model: str = "", api_key: str = "", base_url: str = ""
) -> DeterministicHashEmbedder | LocalNeuralEmbedder | OpenAICompatibleEmbedder:
    if provider == "local":
        return LocalNeuralEmbedder(model=model, dimension=dimension)
    if provider == "openai":
        return OpenAICompatibleEmbedder(api_key=api_key, base_url=base_url, model=model, dimension=dimension)
    return DeterministicHashEmbedder(dimension=dimension)
