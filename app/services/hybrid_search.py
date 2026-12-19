from __future__ import annotations

import math
import re
from collections import Counter

from app.services.ports import DocumentChunk, ScoredChunk

TOKEN_RE = re.compile(r"[a-z0-9]{2,}", re.I)
STOPWORDS = frozenset({
    "is", "to", "of", "in", "on", "at", "by", "as", "be", "or", "an", "do", "it", "we", "us", "no", "so",
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were", "not", "but", "all",
    "what", "when", "where", "how", "who", "which", "into", "about", "your", "our", "their", "you",
    "have", "has", "does", "did", "can", "could", "would", "should", "must", "will", "may",
    "les", "des", "une", "pour", "dans", "sur", "est", "que", "qui", "par", "avec", "aux", "du", "de", "la", "le", "en",
})


def tokenize(text: str) -> list[str]:
    return [t.lower() for t in TOKEN_RE.findall(text) if t.lower() not in STOPWORDS]


def cosine_similarity(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    if not a or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return max(0.0, dot / (norm_a * norm_b))


def _compute_bm25_scores(query_tokens: list[str], chunks: list[DocumentChunk]) -> list[float]:
    if not chunks or not query_tokens:
        return [0.0] * len(chunks)
    doc_tokens = [tokenize(f"{c.title} {c.content}") for c in chunks]
    n_docs = len(chunks)
    avg_dl = sum(len(dt) for dt in doc_tokens) / max(1, n_docs)
    df: Counter[str] = Counter()
    for dt in doc_tokens:
        for term in set(dt):
            df[term] += 1

    k1, b = 1.5, 0.75
    scores: list[float] = []
    for dt in doc_tokens:
        tf = Counter(dt)
        dl = len(dt)
        score = 0.0
        for q in query_tokens:
            if tf[q] == 0:
                continue
            idf = math.log(1.0 + (n_docs - df[q] + 0.5) / (df[q] + 0.5))
            denom = tf[q] + k1 * (1.0 - b + b * (dl / max(1.0, avg_dl)))
            score += idf * (tf[q] * (k1 + 1.0)) / denom
        scores.append(score)
    return scores


def hybrid_rank(
    question: str,
    query_vec: tuple[float, ...],
    chunks: list[DocumentChunk],
    *,
    top_k: int = 5,
    rrf_k: int = 60,
) -> list[ScoredChunk]:
    if not chunks:
        return []
    q_tokens = tokenize(question)
    bm25_raw = _compute_bm25_scores(q_tokens, chunks)
    vec_raw = [cosine_similarity(query_vec, c.embedding) for c in chunks]

    bm25_order = sorted(range(len(chunks)), key=lambda i: bm25_raw[i], reverse=True)
    vec_order = sorted(range(len(chunks)), key=lambda i: vec_raw[i], reverse=True)
    bm25_rank = {idx: rank + 1 for rank, idx in enumerate(bm25_order)}
    vec_rank = {idx: rank + 1 for rank, idx in enumerate(vec_order)}

    scored: list[ScoredChunk] = []
    for i, chunk in enumerate(chunks):
        rrf = (1.0 / (rrf_k + bm25_rank[i])) + (1.0 / (rrf_k + vec_rank[i]))
        lex_strength = bm25_raw[i] / (bm25_raw[i] + 1.5) if bm25_raw[i] > 0.0 else 0.0
        if bm25_raw[i] == 0.0 and vec_raw[i] < 0.30:
            combined = round(vec_raw[i] * 0.4, 4)
        else:
            combined = round(0.65 * max(lex_strength, vec_raw[i]) + 0.35 * min(1.0, rrf * 30.0), 4)
        scored.append(
            ScoredChunk(
                chunk=chunk,
                bm25_score=round(bm25_raw[i], 4),
                vector_score=round(vec_raw[i], 4),
                rrf_score=combined,
            )
        )
    scored.sort(key=lambda s: (s.rrf_score, s.bm25_score, s.vector_score), reverse=True)
    return scored[:top_k]
