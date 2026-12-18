"""Pluggable text embedders: fastembed (real semantic model) with a hashing fallback."""
from __future__ import annotations

import hashlib
import math
import re


def hash_embed(text: str, dim: int = 256) -> list[float]:
    """Hashing-trick bag of unigrams + bigrams, L2-normalised (no model needed)."""
    tokens = re.findall(r"[a-z0-9]+", text.lower().replace("_", " "))
    grams = tokens + [f"{a}_{b}" for a, b in zip(tokens, tokens[1:])]
    vec = [0.0] * dim
    for gram in grams:
        digest = hashlib.md5(gram.encode()).digest()
        vec[int.from_bytes(digest[:4], "little") % dim] += 1.0 if digest[4] % 2 == 0 else -1.0
    norm = math.sqrt(sum(v * v for v in vec))
    if norm == 0:
        vec[0] = 1.0
        return vec
    return [v / norm for v in vec]


class Embedder:
    """Interface: `embed(texts)` plus metadata used to name collections and tune thresholds."""

    name: str = "base"
    dim: int = 0
    query_threshold: float = 0.3

    def embed(self, texts: list[str]) -> list[list[float]]:  # pragma: no cover - interface
        raise NotImplementedError


class HashingEmbedder(Embedder):
    name, dim, query_threshold = "hashing-256", 256, 0.3

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [hash_embed(t, self.dim) for t in texts]


class FastEmbedder(Embedder):
    """ONNX sentence embeddings via `fastembed` (downloads the model on first use)."""

    query_threshold = 0.62

    def __init__(self, model: str) -> None:
        from fastembed import TextEmbedding  # imported lazily: optional heavy dependency

        self._model = TextEmbedding(model_name=model)
        self.name = f"fastembed:{model}"
        self.dim = len(next(iter(self._model.embed(["dimension probe"]))))

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [[float(x) for x in vec] for vec in self._model.embed(texts)]


def build_embedder(provider: str, model: str) -> tuple[Embedder, str]:
    """Return (embedder, warning). Falls back to hashing if the real model is unavailable."""
    if provider == "fastembed":
        try:
            return FastEmbedder(model), ""
        except Exception as exc:  # ImportError, download/network errors, ONNX issues
            return HashingEmbedder(), (
                f"Semantic embeddings unavailable ({type(exc).__name__}); using hashing embeddings. "
                "Install `fastembed` and allow the model download for better retrieval."
            )
    return HashingEmbedder(), ""
