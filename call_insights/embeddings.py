"""Text embeddings for semantic search.

- FastEmbedEmbedder: a real sentence-embedding model (BAAI/bge-small-en-v1.5, 384 dims,
  ONNX on CPU).
- HashingEmbedder: deterministic bag-of-words vectors with the same size, for fast offline tests.
"""

from __future__ import annotations

import hashlib
import re
from typing import Protocol

import numpy as np

DIMENSIONS = 384


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> np.ndarray: ...


class FastEmbedEmbedder:
    def __init__(self, model: str = "BAAI/bge-small-en-v1.5") -> None:
        from fastembed import TextEmbedding

        self.model = TextEmbedding(model_name=model)

    def embed(self, texts: list[str]) -> np.ndarray:
        return np.array(list(self.model.embed(texts)), dtype=np.float32)


class HashingEmbedder:
    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), DIMENSIONS), dtype=np.float32)
        for row, text in enumerate(texts):
            for token in re.findall(r"[a-z']+", text.lower()):
                h = int(hashlib.md5(token.encode()).hexdigest(), 16)
                out[row, h % DIMENSIONS] += 1.0 if (h >> 8) % 2 else -1.0
            norm = np.linalg.norm(out[row])
            if norm:
                out[row] /= norm
        return out


def get_embedder(name: str) -> Embedder:
    if name == "fastembed":
        return FastEmbedEmbedder()
    if name == "hashing":
        return HashingEmbedder()
    raise ValueError(f"unknown embedder '{name}'")
