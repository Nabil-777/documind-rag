from __future__ import annotations

from typing import Any


class LocalCrossEncoderReranker:
    """Cross-encoder on CPU through fastembed (ONNX): no API key, text stays on this machine.

    An embedder encodes the question and the passage separately. A cross-encoder reads them
    together, so it can tell "same subject" from "answers the question". It is slower,
    which is why it only sees the best candidates of the hybrid search.
    """

    def __init__(self, *, model: str, backend: Any | None = None) -> None:
        if backend is None:
            try:
                from fastembed.rerank.cross_encoder import TextCrossEncoder
            except ImportError as exc:
                raise RuntimeError("RERANKER=local needs fastembed: pip install -r requirements-local.txt") from exc
            backend = TextCrossEncoder(model_name=model)
        self._backend = backend

    def score(self, question: str, passages: list[str]) -> list[float]:
        """One raw relevance score (logit) per passage, in the same order."""
        if not passages:
            return []
        return [float(x) for x in self._backend.rerank(question, passages)]
