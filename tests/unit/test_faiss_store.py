"""Unit tests for FAISSStore (no OpenAI calls — synthetic embeddings)."""

import json
import tempfile
from pathlib import Path

import numpy as np
import pytest

from src.ingestion.chunker import Chunk
from src.vectorstore.faiss_store import FAISSStore


def _make_chunks(n: int = 3) -> list[Chunk]:
    return [
        Chunk(text=f"Chunk {i} content", metadata={"chunk_type": "tag", "tag_number": str(i)})
        for i in range(n)
    ]


def _make_embeddings(n: int = 3, dim: int = 8) -> np.ndarray:
    rng = np.random.default_rng(42)
    vecs = rng.random((n, dim)).astype(np.float32)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    return vecs / norms


class TestFAISSStoreBuildAndQuery:
    def test_add_and_search(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = FAISSStore(index_dir=tmp)
            chunks = _make_chunks(3)
            embs = _make_embeddings(3)
            store.add_chunks(chunks, embs)

            query = embs[[0]]
            results = store.search(query, k=2)
            assert len(results) == 2
            texts = [r[0] for r in results]
            assert "Chunk 0 content" in texts

    def test_top_result_is_closest(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = FAISSStore(index_dir=tmp)
            chunks = _make_chunks(5)
            embs = _make_embeddings(5)
            store.add_chunks(chunks, embs)

            query = embs[[2]]
            results = store.search(query, k=1)
            assert results[0][0] == "Chunk 2 content"

    def test_size_property(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = FAISSStore(index_dir=tmp)
            chunks = _make_chunks(4)
            embs = _make_embeddings(4)
            store.add_chunks(chunks, embs)
            assert store.size == 4

    def test_search_returns_score(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = FAISSStore(index_dir=tmp)
            chunks = _make_chunks(3)
            embs = _make_embeddings(3)
            store.add_chunks(chunks, embs)

            results = store.search(embs[[0]], k=1)
            _, _, score = results[0]
            assert isinstance(score, float)
            assert score > 0.0

    def test_metadata_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = FAISSStore(index_dir=tmp)
            chunks = _make_chunks(2)
            embs = _make_embeddings(2)
            store.add_chunks(chunks, embs)

            results = store.search(embs[[0]], k=1)
            _, meta, _ = results[0]
            assert "tag_number" in meta


class TestFAISSStorePersistence:
    def test_save_and_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = FAISSStore(index_dir=tmp)
            chunks = _make_chunks(3)
            embs = _make_embeddings(3)
            store.add_chunks(chunks, embs)
            store.save()

            assert (Path(tmp) / "fix.index").exists()
            assert (Path(tmp) / "metadata.json").exists()

            store2 = FAISSStore(index_dir=tmp)
            store2.load()
            assert store2.size == 3

    def test_loaded_store_searches_correctly(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = FAISSStore(index_dir=tmp)
            chunks = _make_chunks(3)
            embs = _make_embeddings(3)
            store.add_chunks(chunks, embs)
            store.save()

            store2 = FAISSStore(index_dir=tmp)
            store2.load()
            results = store2.search(embs[[1]], k=1)
            assert results[0][0] == "Chunk 1 content"

    def test_load_raises_if_index_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = FAISSStore(index_dir=tmp)
            with pytest.raises(FileNotFoundError):
                store.load()

    def test_metadata_json_content(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = FAISSStore(index_dir=tmp)
            chunks = _make_chunks(2)
            embs = _make_embeddings(2)
            store.add_chunks(chunks, embs)
            store.save()

            meta = json.loads((Path(tmp) / "metadata.json").read_text())
            assert len(meta) == 2
            assert meta[0]["text"] == "Chunk 0 content"


class TestFAISSStoreEdgeCases:
    def test_k_clamped_to_index_size(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = FAISSStore(index_dir=tmp)
            chunks = _make_chunks(2)
            embs = _make_embeddings(2)
            store.add_chunks(chunks, embs)
            # Requesting more results than index contains should not error
            results = store.search(embs[[0]], k=10)
            assert len(results) == 2

    def test_empty_store_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = FAISSStore(index_dir=tmp)
            embs = _make_embeddings(1)
            with pytest.raises(RuntimeError):
                store.search(embs, k=1)
