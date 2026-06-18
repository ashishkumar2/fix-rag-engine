"""Integration test: full ingest → query pipeline using sample data.

Requires OPENAI_API_KEY. Skipped automatically if the key is missing.
"""

import os
import tempfile
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(
    not os.getenv("OPENAI_API_KEY"),
    reason="OPENAI_API_KEY not set — skipping integration tests",
)


@pytest.fixture(scope="module")
def indexed_store(tmp_path_factory):
    """Ingest data/sample/ into a temp FAISS index and return the index dir."""
    from dotenv import load_dotenv
    load_dotenv()

    from src.embeddings.openai_embedder import OpenAIEmbedder
    from src.ingestion.chunker import chunk_text
    from src.ingestion.loaders import load_file
    from src.vectorstore.faiss_store import FAISSStore

    sample_path = Path("data/sample/fix42_excerpt.txt")
    assert sample_path.exists(), "Sample data not found at data/sample/fix42_excerpt.txt"

    index_dir = str(tmp_path_factory.mktemp("index"))
    store = FAISSStore(index_dir=index_dir)
    embedder = OpenAIEmbedder()

    text_blocks = load_file(sample_path)
    chunks = []
    for block in text_blocks:
        chunks.extend(chunk_text(block, source_file=str(sample_path)))

    assert len(chunks) > 0
    embeddings = embedder.embed([c.text for c in chunks])
    store.add_chunks(chunks, embeddings)
    store.save()
    return index_dir


def test_ingest_produces_chunks(indexed_store):
    from src.vectorstore.faiss_store import FAISSStore
    store = FAISSStore(index_dir=indexed_store)
    store.load()
    assert store.size > 50  # sample file has 150+ tag definitions


def test_tag_49_retrieval(indexed_store):
    from src.embeddings.openai_embedder import OpenAIEmbedder
    from src.vectorstore.faiss_store import FAISSStore

    store = FAISSStore(index_dir=indexed_store)
    store.load()
    embedder = OpenAIEmbedder()

    query_vec = embedder.embed_query("What is tag 49 SenderCompID?")
    results = store.search(query_vec, k=5)

    texts = [r[0] for r in results]
    assert any("49" in t and "SenderCompID" in t for t in texts), (
        "Expected tag 49 SenderCompID in top-5 results"
    )


def test_rag_chain_answers_tag_question(indexed_store):
    from src.rag.chain import FIXRagChain

    chain = FIXRagChain(index_dir=indexed_store)
    result = chain.query("What is the purpose of tag 49?")

    assert result.answer, "Expected a non-empty answer"
    assert "SenderCompID" in result.answer, (
        "Answer should mention SenderCompID for tag 49"
    )
    assert len(result.sources) > 0, "Expected at least one source"


def test_rag_chain_new_order_single(indexed_store):
    from src.rag.chain import FIXRagChain

    chain = FIXRagChain(index_dir=indexed_store)
    result = chain.query("What fields are required in a NewOrderSingle?")

    assert result.answer
    # At minimum, ClOrdID and Symbol should appear
    assert "ClOrdID" in result.answer or "11" in result.answer
    assert "Symbol" in result.answer or "55" in result.answer


def test_rag_chain_session_logon(indexed_store):
    from src.rag.chain import FIXRagChain

    chain = FIXRagChain(index_dir=indexed_store)
    result = chain.query("How does a FIX session logon work?")

    assert result.answer
    assert any(word in result.answer for word in ["Logon", "Initiator", "Acceptor", "HeartBtInt"])


def test_rag_chain_sources_have_metadata(indexed_store):
    from src.rag.chain import FIXRagChain

    chain = FIXRagChain(index_dir=indexed_store)
    result = chain.query("What is the SenderCompID tag?")

    for src in result.sources:
        assert "text" in src
        assert "metadata" in src
        assert "score" in src


def test_fastapi_health_endpoint(indexed_store):
    import os
    os.environ["INDEX_DIR"] = indexed_store

    from httpx import AsyncClient
    from fastapi.testclient import TestClient
    from src.api.app import app

    with TestClient(app) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] in {"ok", "index_not_found"}


def test_fastapi_query_endpoint(indexed_store):
    import os
    os.environ["INDEX_DIR"] = indexed_store

    from fastapi.testclient import TestClient
    from src.api.app import app

    # Reset cached chain so it picks up the test index_dir
    import src.api.app as app_module
    app_module._chain = None

    with TestClient(app) as client:
        resp = client.post("/query", json={"question": "What is tag 56?"})
        assert resp.status_code == 200
        data = resp.json()
        assert "answer" in data
        assert "sources" in data
        assert isinstance(data["sources"], list)
