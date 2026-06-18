"""Unit tests for OpenAIEmbedder (OpenAI calls are mocked)."""

from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from src.embeddings.openai_embedder import OpenAIEmbedder


def _fake_embedding(dim: int = 1536) -> list[float]:
    rng = np.random.default_rng(0)
    v = rng.random(dim).tolist()
    return v


def _make_mock_response(n: int = 2) -> MagicMock:
    response = MagicMock()
    response.data = [MagicMock(embedding=_fake_embedding()) for _ in range(n)]
    return response


class TestOpenAIEmbedder:
    @patch("src.embeddings.openai_embedder.OpenAI")
    def test_embed_returns_ndarray(self, mock_openai_cls):
        mock_client = MagicMock()
        mock_client.embeddings.create.return_value = _make_mock_response(2)
        mock_openai_cls.return_value = mock_client

        embedder = OpenAIEmbedder(api_key="test-key")
        result = embedder.embed(["text one", "text two"])

        assert isinstance(result, np.ndarray)
        assert result.shape == (2, 1536)

    @patch("src.embeddings.openai_embedder.OpenAI")
    def test_embed_vectors_are_normalized(self, mock_openai_cls):
        mock_client = MagicMock()
        mock_client.embeddings.create.return_value = _make_mock_response(3)
        mock_openai_cls.return_value = mock_client

        embedder = OpenAIEmbedder(api_key="test-key")
        result = embedder.embed(["a", "b", "c"])
        norms = np.linalg.norm(result, axis=1)
        np.testing.assert_allclose(norms, np.ones(3), atol=1e-5)

    @patch("src.embeddings.openai_embedder.OpenAI")
    def test_embed_query_shape(self, mock_openai_cls):
        mock_client = MagicMock()
        mock_client.embeddings.create.return_value = _make_mock_response(1)
        mock_openai_cls.return_value = mock_client

        embedder = OpenAIEmbedder(api_key="test-key")
        result = embedder.embed_query("What is tag 49?")

        assert result.shape == (1, 1536)

    @patch("src.embeddings.openai_embedder.OpenAI")
    def test_batching_calls_api_multiple_times(self, mock_openai_cls):
        mock_client = MagicMock()
        mock_client.embeddings.create.side_effect = [
            _make_mock_response(100),
            _make_mock_response(10),
        ]
        mock_openai_cls.return_value = mock_client

        embedder = OpenAIEmbedder(api_key="test-key")
        texts = [f"text {i}" for i in range(110)]
        result = embedder.embed(texts)

        assert mock_client.embeddings.create.call_count == 2
        assert result.shape == (110, 1536)

    @patch("src.embeddings.openai_embedder.OpenAI")
    def test_dtype_is_float32(self, mock_openai_cls):
        mock_client = MagicMock()
        mock_client.embeddings.create.return_value = _make_mock_response(1)
        mock_openai_cls.return_value = mock_client

        embedder = OpenAIEmbedder(api_key="test-key")
        result = embedder.embed(["hello"])
        assert result.dtype == np.float32
