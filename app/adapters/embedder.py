from __future__ import annotations

import hashlib
import math
import re

TOKEN_RE = re.compile(r"[a-z0-9]{2,}", re.I)


class DeterministicHashEmbedder:
    """Fast, zero-dependency feature-hashing embedder (word unigrams + char 3-grams) for offline dev & CI."""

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
