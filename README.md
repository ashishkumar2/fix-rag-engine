# FIX Protocol RAG Knowledge Engine

A retrieval-augmented generation (RAG) system that indexes the FIX Protocol specification corpus using FAISS vector indexing and answers engineering and client-onboarding queries with grounded, source-attributed responses — eliminating hallucination on protocol-specific questions.

## Architecture

```
User query
    │
    ▼
FastAPI /query ──────────────────────┐
    │                                │
CLI scripts/query.py                 │
    │                                ▼
    └──────► RAG Chain (LangChain + GPT-4)
                │              │
                │    top-k context chunks
                │              │
         OpenAI GPT-4    FAISS Retriever
          (temp=0)             │
                ▼              ▼
            Answer       FAISS Index ◄── Ingest Pipeline
          + Sources            │              │
                      metadata.json      FIX-Aware Chunker
                                               │
                                         Document Loaders
                                         (PDF / XML / TXT)
                                               │
                                         data/raw/  (FIX specs)
```

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Vector store | FAISS (`IndexFlatIP` — cosine similarity) |
| Embeddings | OpenAI `text-embedding-3-small` (1536 dims) |
| RAG orchestration | LangChain |
| LLM | OpenAI GPT-4 (`temperature=0`) |
| API | FastAPI |
| Document parsing | PyMuPDF (PDF), ElementTree (XML), built-in (TXT) |

## Quickstart

### 1. Install dependencies

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure

```bash
cp .env.example .env
# Edit .env and add your OpenAI API key:
# OPENAI_API_KEY=sk-...
```

### 3. Ingest sample data (no external PDF needed)

```bash
python scripts/ingest.py
# Output: Indexed 200+ chunks → data/index/fix.index
```

To ingest your own FIX spec documents:

```bash
python scripts/ingest.py --source path/to/fix_specs/
```

### 4. Query via CLI

```bash
# Single question
python scripts/query.py "What is the purpose of tag 49?"

# Interactive REPL
python scripts/query.py
```

**Example session:**

```
Question: What is tag 49?

ANSWER:
Tag 49 is SenderCompID (type: STRING). It contains the assigned value used to
identify the firm sending the message. It is a required header field present in
every FIX message. [FIX 4.2, Section 3 — Standard Header]

SOURCES:
  [1] Tag 49 (SenderCompID) — FIX 4.2 | score=0.962
  [2] Standard Header — FIX 4.2 | score=0.881
```

### 5. Query via REST API

```bash
uvicorn src.api.app:app --reload
```

```bash
# Health check
curl http://localhost:8000/health

# Query
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What fields are required in a NewOrderSingle?"}'

# Upload a document
curl -X POST http://localhost:8000/ingest \
  -F "file=@path/to/fix_spec.pdf"
```

## FIX-Aware Chunking

Standard recursive text splitting produces poor recall on financial protocol specs. This system uses a three-strategy pipeline:

| Strategy | Trigger | Example chunk |
|----------|---------|--------------|
| **Tag/field** | `Tag NNN (Name)` pattern | `"Tag 49 (SenderCompID) [STRING] — Assigned value..."` |
| **Message** | Message header pattern | `"NewOrderSingle (D): Required fields: 11, 55, 54..."` |
| **Section** | Narrative text | `"FIX session establishment follows this sequence..."` |

Every chunk carries metadata: `version`, `message_type`, `tag_number`, `section`, `source_file`. This metadata is returned with every query result so answers can cite the exact spec location.

## Example Queries

| Question | Expected answer content |
|----------|------------------------|
| `"What is tag 49?"` | SenderCompID, STRING, required header field |
| `"What is tag 56?"` | TargetCompID, STRING, required in all messages |
| `"What fields are required in a NewOrderSingle?"` | ClOrdID (11), Symbol (55), Side (54), OrdType (40) |
| `"How does a FIX session logon work?"` | Initiator → Logon (A) → Acceptor → Logon (A) → Heartbeat |
| `"How do I cancel an order?"` | OrderCancelRequest (F), OrigClOrdID, ExecutionReport |
| `"What does OrdStatus=4 mean?"` | Canceled |
| `"What is the HeartBtInt field?"` | Tag 108, heartbeat interval in seconds |
| `"What is a ResendRequest?"` | MsgType=2, used to recover sequence gaps |

## Project Structure

```
fix-rag-engine/
├── src/
│   ├── ingestion/
│   │   ├── loaders.py          # PDF / XML / TXT document loaders
│   │   └── chunker.py          # FIX-aware chunking (tag / message / section)
│   ├── embeddings/
│   │   └── openai_embedder.py  # Batched OpenAI embeddings with retry + normalization
│   ├── vectorstore/
│   │   └── faiss_store.py      # FAISS index build / persist / query
│   ├── rag/
│   │   ├── prompts.py          # FIX system prompt + 5 few-shot Q&A examples
│   │   └── chain.py            # LangChain RAG chain with conversation history
│   └── api/
│       └── app.py              # FastAPI: /health, /query, /ingest
├── data/
│   ├── sample/                 # Bundled FIX 4.2 excerpt (demo without full spec)
│   ├── raw/                    # Drop your FIX spec PDFs / XMLs here
│   └── index/                  # FAISS index (generated, gitignored)
├── scripts/
│   ├── ingest.py               # CLI ingestion pipeline
│   └── query.py                # CLI query REPL
└── tests/
    ├── unit/                   # Chunker, FAISS store, embedder (all mocked)
    └── integration/            # Full pipeline test (requires OPENAI_API_KEY)
```

## Testing

```bash
# Unit tests (no API key required)
pytest tests/unit/ -v

# Integration tests (requires OPENAI_API_KEY in .env)
pytest tests/integration/ -v
```

## Configuration

All configuration is via environment variables (`.env`):

| Variable | Default | Description |
|----------|---------|-------------|
| `OPENAI_API_KEY` | — | **Required** — your OpenAI API key |
| `OPENAI_EMBEDDING_MODEL` | `text-embedding-3-small` | Embedding model |
| `OPENAI_CHAT_MODEL` | `gpt-4` | Chat completion model |
| `INDEX_DIR` | `data/index` | Path for FAISS index files |
| `RAG_TOP_K` | `5` | Number of context chunks retrieved per query |
| `RAG_TEMPERATURE` | `0` | LLM temperature (0 = deterministic / factual) |

## Extending the Corpus

To add new FIX specification documents:

1. Copy PDFs or XMLs to `data/raw/`
2. Run `python scripts/ingest.py --source data/raw/`
3. The new chunks are appended to the existing index

Supported file types: `.txt`, `.pdf` (via PyMuPDF), `.xml` (FIX Repository format)

## Hallucination Prevention

- **Temperature=0** — deterministic output, no creative generation
- **Grounded prompt** — LLM is instructed to answer only from retrieved context
- **Source attribution** — every answer includes the specific chunks used
- **Few-shot examples** — 5 Q&A pairs in the system prompt demonstrate the expected citation format
- **FAISS cosine similarity** — vectors are L2-normalized so similarity scores are meaningful
