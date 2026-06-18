"""FAISS vector store with sidecar metadata JSON.

Index file:   <index_dir>/fix.index
Metadata file: <index_dir>/metadata.json

Metadata JSON is a list parallel to the FAISS internal IDs:
  [ {"text": "...", "chunk_type": "tag", "tag_number": "49", ...}, ... ]
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import faiss
import numpy as np

from src.ingestion.chunker import Chunk

_INDEX_FILE = "fix.index"
_META_FILE = "metadata.json"


class FAISSStore:
    def __init__(self, index_dir: str | None = None) -> None:
        self.index_dir = Path(index_dir or os.getenv("INDEX_DIR", "data/index"))
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self._index: faiss.IndexFlatIP | None = None
        self._metadata: list[dict[str, Any]] = []

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def _index_path(self) -> Path:
        return self.index_dir / _INDEX_FILE

    def _meta_path(self) -> Path:
        return self.index_dir / _META_FILE

    def save(self) -> None:
        if self._index is None:
            raise RuntimeError("Index is empty — nothing to save.")
        faiss.write_index(self._index, str(self._index_path()))
        self._meta_path().write_text(json.dumps(self._metadata, indent=2), encoding="utf-8")

    def load(self) -> None:
        idx_path = self._index_path()
        meta_path = self._meta_path()
        if not idx_path.exists():
            raise FileNotFoundError(f"No FAISS index at {idx_path}. Run ingest first.")
        self._index = faiss.read_index(str(idx_path))
        self._metadata = json.loads(meta_path.read_text(encoding="utf-8"))

    # ------------------------------------------------------------------
    # Building
    # ------------------------------------------------------------------

    def add_chunks(self, chunks: list[Chunk], embeddings: np.ndarray) -> None:
        """Add chunks + their pre-computed embeddings to the index."""
        if embeddings.shape[0] != len(chunks):
            raise ValueError("embeddings and chunks must have the same length.")

        dim = embeddings.shape[1]
        if self._index is None:
            self._index = faiss.IndexFlatIP(dim)

        self._index.add(embeddings)
        for chunk in chunks:
            self._metadata.append({"text": chunk.text, **chunk.metadata})

    # ------------------------------------------------------------------
    # Query
    # ------------------------------------------------------------------

    def search(
        self, query_embedding: np.ndarray, k: int = 5
    ) -> list[tuple[str, dict[str, Any], float]]:
        """Return top-k results as (text, metadata, score) tuples."""
        if self._index is None or self._index.ntotal == 0:
            raise RuntimeError("Index is empty. Run ingest first.")

        k = min(k, self._index.ntotal)
        scores, indices = self._index.search(query_embedding, k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            meta = self._metadata[idx]
            text = meta.pop("text")
            results.append((text, dict(meta), float(score)))
            meta["text"] = text  # restore — metadata is shared reference

        return results

    @property
    def size(self) -> int:
        return self._index.ntotal if self._index else 0
