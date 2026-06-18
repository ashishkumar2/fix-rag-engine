"""OpenAI embedding wrapper with batching, retry, and L2 normalization.

Vectors are normalized before storage so FAISS IndexFlatIP gives cosine similarity.
"""

from __future__ import annotations

import os
import time
from typing import Sequence

import numpy as np
from openai import OpenAI
from tenacity import retry, stop_after_attempt, wait_exponential

_BATCH_SIZE = 100


class OpenAIEmbedder:
    def __init__(
        self,
        model: str | None = None,
        api_key: str | None = None,
    ) -> None:
        self.model = model or os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
        self.client = OpenAI(api_key=api_key or os.getenv("OPENAI_API_KEY"))
        self.dimensions = 1536  # text-embedding-3-small output size

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        response = self.client.embeddings.create(model=self.model, input=texts)
        return [item.embedding for item in response.data]

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        """Return normalized float32 embeddings, shape (N, dimensions)."""
        all_embeddings: list[list[float]] = []
        texts = list(texts)
        for i in range(0, len(texts), _BATCH_SIZE):
            batch = texts[i : i + _BATCH_SIZE]
            all_embeddings.extend(self._embed_batch(batch))

        arr = np.array(all_embeddings, dtype=np.float32)
        # L2 normalize so dot product == cosine similarity
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1, norms)
        return arr / norms

    def embed_query(self, text: str) -> np.ndarray:
        """Return a single normalized query vector, shape (1, dimensions)."""
        return self.embed([text])
