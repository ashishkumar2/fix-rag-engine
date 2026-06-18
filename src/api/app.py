"""FastAPI application exposing the FIX Protocol RAG engine over HTTP.

Endpoints:
  GET  /health          — liveness + index size
  POST /query           — ask a question, get answer + sources
  POST /ingest          — upload a document file and re-index
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel

load_dotenv()

from src.embeddings.openai_embedder import OpenAIEmbedder
from src.ingestion.chunker import chunk_text
from src.ingestion.loaders import load_file
from src.rag.chain import FIXRagChain
from src.vectorstore.faiss_store import FAISSStore

app = FastAPI(
    title="FIX Protocol RAG Knowledge Engine",
    description="Retrieval-Augmented Generation over the FIX Protocol specification corpus.",
    version="1.0.0",
)

# Lazy-loaded singletons
_chain: FIXRagChain | None = None
_sessions: dict[str, FIXRagChain] = {}


def _get_chain(session_id: str | None = None) -> FIXRagChain:
    if session_id:
        if session_id not in _sessions:
            _sessions[session_id] = FIXRagChain()
        return _sessions[session_id]

    global _chain
    if _chain is None:
        _chain = FIXRagChain()
    return _chain


# ------------------------------------------------------------------
# Schemas
# ------------------------------------------------------------------

class QueryRequest(BaseModel):
    question: str
    session_id: Optional[str] = None


class SourceItem(BaseModel):
    text: str
    metadata: dict[str, Any]
    score: float


class QueryResponse(BaseModel):
    answer: str
    sources: list[SourceItem]


class IngestResponse(BaseModel):
    doc_id: str
    chunks_added: int
    message: str


class HealthResponse(BaseModel):
    status: str
    index_size: int


# ------------------------------------------------------------------
# Routes
# ------------------------------------------------------------------

@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    try:
        store = FAISSStore()
        store.load()
        return HealthResponse(status="ok", index_size=store.size)
    except FileNotFoundError:
        return HealthResponse(status="index_not_found", index_size=0)


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest) -> QueryResponse:
    try:
        chain = _get_chain(req.session_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=f"Index not ready: {exc}. Run ingest first.")

    result = chain.query(req.question)
    return QueryResponse(
        answer=result.answer,
        sources=[
            SourceItem(text=s["text"], metadata=s["metadata"], score=s["score"])
            for s in result.sources
        ],
    )


@app.post("/ingest", response_model=IngestResponse)
async def ingest(file: UploadFile = File(...)) -> IngestResponse:
    allowed_exts = {".txt", ".pdf", ".xml"}
    suffix = Path(file.filename or "upload").suffix.lower()
    if suffix not in allowed_exts:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{suffix}'. Allowed: {allowed_exts}",
        )

    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = Path(tmp.name)

    try:
        text_blocks = load_file(tmp_path)
        chunks = []
        for block in text_blocks:
            chunks.extend(chunk_text(block, source_file=file.filename or "upload"))

        if not chunks:
            raise HTTPException(status_code=422, detail="No chunks extracted from document.")

        embedder = OpenAIEmbedder()
        embeddings = embedder.embed([c.text for c in chunks])

        store = FAISSStore()
        try:
            store.load()
        except FileNotFoundError:
            pass  # first ingest — empty store is fine

        store.add_chunks(chunks, embeddings)
        store.save()

        # Invalidate cached chain so next query reloads the updated index
        global _chain
        _chain = None
        _sessions.clear()

        doc_id = file.filename or "upload"
        return IngestResponse(
            doc_id=doc_id,
            chunks_added=len(chunks),
            message=f"Successfully indexed {len(chunks)} chunks from '{doc_id}'.",
        )
    finally:
        tmp_path.unlink(missing_ok=True)
