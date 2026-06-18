# CLAUDE.md — FIX Protocol RAG Knowledge Engine

## Project overview

Python RAG system that indexes FIX Protocol specification documents into a FAISS vector store and answers engineering/onboarding queries with grounded, source-attributed responses. Uses OpenAI `text-embedding-3-small` for embeddings and GPT-4 (temperature=0) for generation.

## Key commands

```bash
# Install
pip install -r requirements.txt
cp .env.example .env  # add OPENAI_API_KEY

# Ingest (default: data/sample/)
python scripts/ingest.py
python scripts/ingest.py --source data/raw/

# Query CLI
python scripts/query.py "What is tag 49?"
python scripts/query.py   # interactive REPL

# API server
uvicorn src.api.app:app --reload   # http://localhost:8000

# Tests
pytest tests/unit/ -v              # no API key required
pytest tests/integration/ -v      # requires OPENAI_API_KEY
```

## Module structure

```
src/ingestion/    loaders.py (PDF/XML/TXT) + chunker.py (FIX-aware strategy)
src/embeddings/   openai_embedder.py (batched, retry, L2-normalized)
src/vectorstore/  faiss_store.py (IndexFlatIP, persist, query)
src/rag/          prompts.py (system prompt + few-shot) + chain.py (LangChain)
src/api/          app.py (FastAPI: /health /query /ingest)
scripts/          ingest.py, query.py
data/sample/      fix42_excerpt.txt — bundled corpus for demo/tests
data/index/       fix.index + metadata.json (generated, gitignored)
```

## Key source files

| File | What it does |
|------|-------------|
| `src/ingestion/chunker.py` | Three-strategy FIX-aware chunking: tag defs → message blocks → section splits |
| `src/embeddings/openai_embedder.py` | Batch 100, retry 3×, L2-normalize before FAISS write |
| `src/vectorstore/faiss_store.py` | IndexFlatIP (cosine via dot product), sidecar metadata.json |
| `src/rag/prompts.py` | FIX system prompt + 5 few-shot examples (tag, message, session, cancel, reject) |
| `src/rag/chain.py` | FIXRagChain: retrieve → prompt → GPT-4 → RAGResult(answer, sources) |
| `src/api/app.py` | FastAPI: GET /health, POST /query, POST /ingest |

## Architecture decisions

- **IndexFlatIP over IndexIVFFlat** — corpus size < 100k chunks; flat index avoids quantization loss and approximation errors on a spec that needs precise retrieval
- **L2 normalization before FAISS** — enables cosine similarity via inner product without a separate normalization step at query time
- **temperature=0** — protocol specs have exact answers; temperature > 0 risks paraphrasing field names incorrectly
- **FIX-aware chunking over recursive splitting** — tag 49 and its description should always be in the same chunk; recursive splitting would split "Tag 49 (SenderCompID) [STRING]" from its description
- **Sidecar metadata JSON** — FAISS stores only vectors; metadata (chunk_type, tag_number, version, source_file) lives in parallel metadata.json keyed by FAISS ID

## Testing conventions

- Naming: `test_<what>_<condition>` or `Test<Class>::test_<method>`
- Unit tests: mock OpenAI (`@patch("src.embeddings.openai_embedder.OpenAI")`), use synthetic numpy embeddings for FAISS tests
- Integration tests: real OpenAI calls against `data/sample/fix42_excerpt.txt`; auto-skipped when `OPENAI_API_KEY` is absent
- No Testcontainers needed — FAISS is in-process; temp dirs via `tmp_path_factory`

## Common tasks

**Add a new document type:**
1. Add a loader function in `src/ingestion/loaders.py`
2. Register the file extension in `load_file()` dispatch

**Add a new chunk strategy:**
1. Add detection regex in `src/ingestion/chunker.py`
2. Assign a `chunk_type` value and extend metadata dict
3. Add unit test in `tests/unit/test_chunker.py`

**Change the LLM model:**
- Set `OPENAI_CHAT_MODEL` in `.env` (default: `gpt-4`)
- For faster/cheaper iteration use `gpt-4o` or `gpt-4o-mini`

**Change the embedding model:**
- Set `OPENAI_EMBEDDING_MODEL` in `.env`
- **Important**: if you change the model, the existing index is invalid — delete `data/index/` and re-ingest

**Tune retrieval:**
- `RAG_TOP_K` (default: 5) — increase for broader context, decrease to reduce noise

## Environment variables

| Variable | Default | Notes |
|----------|---------|-------|
| `OPENAI_API_KEY` | — | Required |
| `OPENAI_EMBEDDING_MODEL` | `text-embedding-3-small` | 1536 dims |
| `OPENAI_CHAT_MODEL` | `gpt-4` | Any OpenAI chat model |
| `INDEX_DIR` | `data/index` | Where FAISS index is saved |
| `RAG_TOP_K` | `5` | Number of retrieved chunks |
| `RAG_TEMPERATURE` | `0` | LLM temperature |
