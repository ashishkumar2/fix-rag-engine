<div align="center">

# FIX Protocol RAG Knowledge Engine

**Retrieval-augmented answers to FIX Protocol questions — grounded in the spec, never hallucinated.**

[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![FAISS](https://img.shields.io/badge/FAISS-IndexFlatIP-00897B?style=flat-square)](https://github.com/facebookresearch/faiss)
[![LangChain](https://img.shields.io/badge/LangChain-0.2+-1C3C3C?style=flat-square)](https://langchain.com)
[![OpenAI](https://img.shields.io/badge/OpenAI-GPT--4-412991?style=flat-square&logo=openai&logoColor=white)](https://openai.com)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111+-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![License](https://img.shields.io/badge/license-MIT-blue?style=flat-square)](LICENSE)

[Quick Start](#-quick-start) · [Architecture](#-architecture) · [FIX-Aware Chunking](#-fix-aware-chunking) · [Example Queries](#-example-queries) · [REST API](#-rest-api)

</div>

---

## The Problem

A client messages at 8:47 AM asking why their order got a `SessionRejectReason=5`. A junior engineer opens a browser, searches "FIX 4.2 session reject reason 5", lands on a forum from 2009, reads three contradictory answers, and finally digs up the right page in a 300-page PDF. **Fifteen minutes gone. The market opened six minutes ago.**

Asking ChatGPT is faster — but for protocol specifics, it hallucinates. It might give a plausible answer that's correct for FIX 5.0 but wrong for 4.2. It might invent a tag number that doesn't exist. In financial software, a wrong answer can mean a broken integration, a failed certification test, or an order going to the wrong market.

**This system forces the model to answer only from the actual spec text, and cite which section it drew from.**

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│  INGEST  (build time)                                           │
│                                                                 │
│  Spec Docs  ──►  FIX-Aware Chunker  ──►  Embed  ──►  FAISS    │
│  PDF/XML/TXT      tag · message · section    text-embedding-3-small │
└─────────────────────────────────────────────────────────────────┘
                                                     │
                                               FAISS Index
                                             + metadata.json
                                                     │
┌─────────────────────────────────────────────────────────────────┐
│  QUERY  (run time)                                              │
│                                                                 │
│  Question  ──►  Embed query  ──►  Top-5 retrieval  ──►  GPT-4 │
│                                        ▲               temp=0  │
│                               reads context chunks             │
│                                                        │        │
│                                              Answer + Sources   │
└─────────────────────────────────────────────────────────────────┘
```

Three layers working together:

| Layer | What it does |
|-------|-------------|
| **Ingest pipeline** | Loads FIX spec documents, splits them with FIX-aware chunking, embeds with `text-embedding-3-small`, stores in FAISS |
| **FAISS retriever** | Embeds the question at query time, cosine-similarity search returns the top-5 most relevant spec chunks |
| **LangChain RAG chain** | Feeds chunks as context to GPT-4 with a FIX-specific system prompt, returns grounded answer + source attribution |

---

## FIX-Aware Chunking

Standard recursive text splitting degrades recall on protocol specs. This system uses a **three-strategy priority pipeline** instead of LangChain's default recursive splitter.

### Why it matters

A naive splitter would cut this in the middle:

```
Tag 49 (SenderCompID) [STRING] — Assigned value used to identify
  the firm sending the message. Required in every FIX message.
```

...putting the tag header in one chunk and the description in another. When a user asks "What is tag 49?", the retriever might return the description without the tag name. The answer degrades.

### The three strategies

**Strategy 1 — Tag / field definition chunks**

Every tag definition becomes one self-contained chunk with metadata:

```
Tag 49 (SenderCompID) [STRING] — Assigned value used to identify
the firm sending the message. Required in every FIX message.

# metadata: tag_number=49  tag_name=SenderCompID
#            version="FIX 4.2"  source_file=spec.txt
```

**Strategy 2 — Message block chunks**

Each FIX message type and all its fields stay together:

```
NewOrderSingle (D):
Required fields:
  - 11 (ClOrdID)      [STRING]        Unique identifier for order
  - 55 (Symbol)       [STRING]        Ticker symbol
  - 54 (Side)         [CHAR]          1=Buy, 2=Sell
  - 60 (TransactTime) [UTCTIMESTAMP]
  - 40 (OrdType)      [CHAR]          1=Market, 2=Limit

# metadata: message_name=NewOrderSingle  message_type=D  version="FIX 4.2"
```

**Strategy 3 — Section / narrative chunks**

Remaining prose (session establishment rules, data types, workflow explanations) is split at 800-character boundaries with 200-character overlap.

| Strategy | Trigger pattern | Metadata captured |
|----------|----------------|------------------|
| Tag definition | `Tag NNN (Name)` regex | `tag_number`, `tag_name`, `version` |
| Message block | Message header regex | `message_name`, `message_type`, `version` |
| Section narrative | Fallback — 800/200 sliding window | `section`, `version` |

---

## Hallucination Prevention

Four layers working together so the model answers from the spec — and only the spec:

**1. Temperature = 0** — The LLM generates deterministically. No creative extrapolation, no paraphrasing that turns `1=Buy` into `0=Buy`.

**2. Grounded system prompt**

```
You are a senior FIX Protocol expert.
Answer ONLY from the provided context. If the context does not
contain enough information, say so explicitly.
NEVER hallucinate tag numbers, field names, or message types.
Always cite the spec version and section.
```

**3. Few-shot examples** — Five Q&A pairs in the prompt demonstrate the expected citation format: tag lookup, message workflow, session establishment, order cancel, reject handling.

**4. Source attribution on every response** — Every answer ships with the exact chunks used and their similarity scores. Score < 0.7 → model says it doesn't have enough information rather than guessing.

---

## Example Queries

### Tag lookup

```
$ python scripts/query.py "What is tag 49?"

ANSWER:
Tag 49 is SenderCompID (type: STRING). It contains the assigned
value used to identify the firm sending the message. It is a
required header field present in every FIX message.
[FIX 4.2, Section 3 — Standard Header]

SOURCES:
  [1] Tag 49 (SenderCompID) — FIX 4.2 | score=0.962
  [2] Standard Header        — FIX 4.2 | score=0.881
```

### Order cancellation workflow

```
$ python scripts/query.py "How do I cancel an existing order?"

ANSWER:
Send an OrderCancelRequest (MsgType=F) referencing the original order:
  - 11 ClOrdID      new unique cancel request ID
  - 41 OrigClOrdID  ClOrdID of the order to cancel
  - 55 Symbol       must match the original order
  - 54 Side         must match the original order
  - 60 TransactTime time of cancel request

The broker responds with ExecutionReport (8) where OrdStatus (39)=4
(Canceled) on success, or OrderCancelReject (9) on failure.
[FIX 4.2, Section 4.7 — Order Cancel Request]

SOURCES:
  [1] OrderCancelRequest (F) — FIX 4.2 | score=0.941
  [2] ExecutionReport (8)    — FIX 4.2 | score=0.876
```

### Session reject debugging

```
$ python scripts/query.py "What does SessionRejectReason=5 mean?"

ANSWER:
SessionRejectReason=5 means ValueOutOfRange. This indicates that
a field value in the rejected message was outside the valid range
for that tag. Common causes: a price or quantity field with a
negative value, or an enum field with an unrecognized code.
[FIX 4.2, Section 3.3 — Reject, Tag 373]
```

> That last one would have taken 15 minutes to find in the spec. It took 2 seconds.

### More queries that work out of the box

| Question | Expected answer content |
|----------|------------------------|
| `"What is tag 56?"` | TargetCompID, STRING, required in all messages |
| `"How does a FIX session logon work?"` | Initiator → Logon (A) → Acceptor → Logon (A) → Heartbeat |
| `"What does OrdStatus=4 mean?"` | Canceled |
| `"What is the HeartBtInt field?"` | Tag 108, heartbeat interval in seconds |
| `"What is a ResendRequest?"` | MsgType=2, used to recover sequence gaps |

---

## Quick Start

### 1 · Install dependencies

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2 · Configure

```bash
cp .env.example .env
# Edit .env and add your OpenAI API key:
# OPENAI_API_KEY=sk-...
```

### 3 · Ingest the bundled sample corpus

The repo ships with a FIX 4.2 excerpt — 150+ tag definitions and 5 message specs. No external PDF needed.

```bash
python scripts/ingest.py
# Indexed 200+ chunks → data/index/fix.index
```

To ingest your own FIX spec documents:

```bash
python scripts/ingest.py --source path/to/fix_specs/
```

### 4 · Query via CLI

```bash
# Single question
python scripts/query.py "What is the purpose of tag 49?"

# Interactive REPL (supports follow-up questions and conversation history)
python scripts/query.py
```

Type `reset` in the REPL to clear conversation history, `quit` or `exit` to stop.

---

## REST API

```bash
uvicorn src.api.app:app --reload
# OpenAPI docs → http://localhost:8000/docs
```

| Method | Endpoint | Payload | Response |
|--------|----------|---------|----------|
| `GET` | `/health` | — | `{status, index_size}` |
| `POST` | `/query` | `{question, session_id?}` | `{answer, sources}` |
| `POST` | `/ingest` | multipart file upload | `{chunks_added, doc_id}` |

```bash
# Health check
curl http://localhost:8000/health

# Query (stateless)
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What fields are required in a NewOrderSingle?"}'

# Query (session-aware, multi-turn)
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What about tag 41?", "session_id": "my-session"}'

# Upload a document
curl -X POST http://localhost:8000/ingest \
  -F "file=@path/to/fix_spec.pdf"
```

---

## Who This Is For

<table>
<tr>
<td width="50%" valign="top">

**FinTech Engineers** — building or integrating a FIX engine
- Which tags are required vs optional in ExecutionReport?
- What's the valid range for `OrdType`?
- How does `ResendRequest` work on a sequence gap?
- `ExecType` vs `ExecTransType` — what's the difference?

</td>
<td width="50%" valign="top">

**Client Onboarding Teams** — tier-1 protocol support
- What message do I send to modify an order?
- How do I read `OrdStatus` in an ExecutionReport?
- Why am I getting a `SessionRejectReason=1`?

</td>
</tr>
<tr>
<td width="50%" valign="top">

**Compliance & QA** — certifying an implementation
- Confirm exactly which fields a message type requires
- Validate implementation against the cited spec section
- Catch enum and range mismatches before go-live

</td>
<td width="50%" valign="top">

**Junior Engineers** — asking "dumb questions" safely
- No more interrupting senior engineers mid-flow
- Every answer cites the exact section to read deeper
- The wall of spec text becomes searchable in plain English

</td>
</tr>
</table>

---

## Technical Stack

| Component | Choice | Why |
|-----------|--------|-----|
| Vector store | `FAISS IndexFlatIP` | Spec corpus fits in memory; flat index avoids quantization errors that could mis-rank exact tag matches |
| Embeddings | `text-embedding-3-small` | 1536 dims, excellent retrieval quality, ~$0.02/1M tokens |
| Normalization | L2 before FAISS | Enables cosine similarity via dot product with no extra step at query time |
| LLM | `GPT-4 · temp=0` | Deterministic output for factual protocol queries |
| Orchestration | LangChain | `ConversationalRetrievalChain` for multi-turn Q&A |
| API | FastAPI | Session-aware `/query`, file-upload `/ingest`, `/health` |
| Document parsing | PyMuPDF · ElementTree · built-in | PDF, FIX Repository XML, TXT |

---

## Project Structure

```
fix-rag-engine/
├── src/
│   ├── ingestion/
│   │   ├── loaders.py          # PDF / XML / TXT document loaders
│   │   └── chunker.py          # FIX-aware chunking (tag / message / section)
│   ├── embeddings/
│   │   └── openai_embedder.py  # Batched OpenAI embeddings, retry, L2 normalization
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
│   └── query.py                # CLI query / interactive REPL
└── tests/
    ├── unit/                   # Chunker, FAISS store, embedder (mocked — no API key)
    └── integration/            # Full pipeline test (requires OPENAI_API_KEY)
```

---

## Configuration

All configuration is via environment variables (`.env`):

| Variable | Default | Description |
|----------|---------|-------------|
| `OPENAI_API_KEY` | — | **Required** |
| `OPENAI_EMBEDDING_MODEL` | `text-embedding-3-small` | Embedding model (1536 dims) |
| `OPENAI_CHAT_MODEL` | `gpt-4` | Chat completion model |
| `INDEX_DIR` | `data/index` | Path for FAISS index files |
| `RAG_TOP_K` | `5` | Context chunks retrieved per query |
| `RAG_TEMPERATURE` | `0` | LLM temperature (0 = deterministic) |

> **Changing the embedding model?** Delete `data/index/` and re-ingest — the existing index is invalid with a different model.

---

## Testing

```bash
# Unit tests — no API key required
pytest tests/unit/ -v

# Integration tests — requires OPENAI_API_KEY in .env
pytest tests/integration/ -v
```

Unit tests mock the OpenAI client (`@patch("src.embeddings.openai_embedder.OpenAI")`) and use synthetic numpy embeddings for FAISS tests. Integration tests run against the bundled `data/sample/fix42_excerpt.txt` with real embeddings.

---

## Extending the Corpus

The chunking strategy is pattern-based (regex on tag and message headers), so it works across FIX 4.x, 5.0, and FIXT 1.1 without modification:

```bash
# Add full spec documents
cp your_fix50_spec.pdf data/raw/
python scripts/ingest.py --source data/raw/
```

New chunks are appended to the existing index. Metadata tracks the version of each chunk so the LLM can answer version-specific questions like *"Does FIX 4.2 support tag 370?"*

Supported file types: `.txt`, `.pdf` (PyMuPDF), `.xml` (FIX Repository format).

---

## Roadmap

- **Multi-version conflict detection** — flag when the same tag behaves differently across versions
- **Integration test validator** — given a FIX message log, validate it against the spec automatically
- **Broker-specific extension support** — index custom tag dictionaries published by brokers
- **Embedding cache** — skip re-embedding unchanged spec sections on re-ingest

---

<div align="center">

**If this saves you time, give it a star.**
If you extend it for your broker's custom tags or another FIX version, a PR is very welcome.

*Built with Python · FAISS · LangChain · OpenAI Embeddings*

</div>
