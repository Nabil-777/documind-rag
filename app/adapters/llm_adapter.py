from __future__ import annotations

import json
import re
import urllib.error
import urllib.request

from app.services.hybrid_search import tokenize
from app.services.ports import ScoredChunk

SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


class GroundedExtractiveSynthesizer:
    """Deterministic zero-hallucination synthesizer that extracts best evidence sentences with inline [chunk_id]."""

    def synthesize(self, question: str, chunks: list[ScoredChunk]) -> str:
        q_terms = set(tokenize(question))
        selected: list[tuple[float, str, str]] = []
        for item in chunks[:3]:
            sentences = [s.strip() for s in SENTENCE_SPLIT_RE.split(item.chunk.content) if s.strip()]
            for sent in sentences:
                s_terms = set(tokenize(sent))
                overlap = len(q_terms & s_terms)
                score = overlap + item.rrf_score
                selected.append((score, sent, item.chunk.chunk_id))
        selected.sort(key=lambda x: x[0], reverse=True)

        lines: list[str] = []
        seen: set[str] = set()
        for _, sent, cid in selected:
            if sent in seen:
                continue
            seen.add(sent)
            lines.append(f"{sent} [{cid}]")
            if len(lines) >= 2:
                break
        if not lines and chunks:
            top = chunks[0].chunk
            lines.append(f"{top.content[:220]} [{top.chunk_id}]")
        return " ".join(lines)


class OpenAICompatibleSynthesizer:
    """OpenAI / Groq / Gemini-compatible HTTP synthesizer with strict citation prompt."""

    def __init__(self, *, api_key: str, base_url: str, model: str, fallback: GroundedExtractiveSynthesizer) -> None:
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._fallback = fallback

    def synthesize(self, question: str, chunks: list[ScoredChunk]) -> str:
        if not self._api_key:
            return self._fallback.synthesize(question, chunks)
        context = "\n\n".join(
            f"[{s.chunk.chunk_id}] (Title: {s.chunk.title}, Page {s.chunk.page}): {s.chunk.content}"
            for s in chunks[:4]
        )
        payload = json.dumps({
            "model": self._model,
            "temperature": 0.1,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "Answer strictly using the provided context. Cite every factual claim inline "
                        "using [chunk_id]. If the context lacks the answer, state that you cannot answer."
                    ),
                },
                {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
            ],
        }).encode("utf-8")
        req = urllib.request.Request(
            f"{self._base_url}/chat/completions",
            data=payload,
            headers={"Authorization": f"Bearer {self._api_key}", "Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                return body["choices"][0]["message"]["content"].strip()
        except (urllib.error.URLError, TimeoutError, ValueError, KeyError, IndexError, TypeError, AttributeError):
            # Network failure or an unexpected response shape: answer extractively instead
            return self._fallback.synthesize(question, chunks)
