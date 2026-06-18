# I Built a RAG System That Answers FIX Protocol Questions Without Hallucinating

## How FAISS + LangChain + OpenAI Embeddings eliminate the spec-diving tax for financial engineers

---

If you've ever worked in electronic trading, you know the drill.

A client messages at 8:47 AM asking why their order got a `SessionRejectReason=5`. A junior engineer opens a browser tab, searches "FIX 4.2 session reject reason 5", lands on a forum from 2009, reads three contradictory answers, and finally digs up the right page in a 300-page PDF. Fifteen minutes gone. The market opened six minutes ago.

Or a new joiner asks: *"What's the difference between tag 37 and tag 11?"* and you watch a senior engineer stop what they're doing to answer a question that's on page 47 of the spec.

The FIX Protocol specification is the lingua franca of global electronic trading — used by banks, brokers, exchanges, hedge funds, and ECNs for order routing, market data, trade confirmation, and post-trade processing. It is also notoriously hard to navigate. The spec runs hundreds of pages across multiple versions (FIX 4.0 through 5.0 SP2, FIXT 1.1), each with thousands of tags, dozens of message types, and session-layer rules that trip up even experienced engineers.

So I built a RAG (Retrieval-Augmented Generation) system that indexes the FIX specification corpus into a FAISS vector store and answers protocol questions with grounded, source-attributed responses — no hallucination, no spec-diving, no forum rabbit holes.

This article walks through what I built, why the architecture choices matter for financial protocol documentation, and how you can use it yourself.

---

## The Problem With Using ChatGPT for FIX Questions

The obvious first instinct is to just ask ChatGPT. And for general FIX questions, it's surprisingly good — up to a point.

The problem is **hallucination on specifics**. Ask "What are the required fields in a NewOrderSingle?" and you'll get a confident answer. Ask "What does OrdRejReason=7 mean?" or "What's the valid range for SessionRejectReason?" and the model starts confabulating. It might give you a plausible-sounding answer that's wrong for FIX 4.2 but correct for 5.0. It might invent a tag that doesn't exist.

In financial software, a wrong answer isn't just annoying — it can mean a broken integration, a failed certification test, or worse, an order that goes to the wrong market.

The fix is RAG: force the model to answer *only* from the actual spec text, and cite which section it drew from.

---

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
```

Three layers working together:

1. **Ingest pipeline** — loads FIX spec documents, splits them into semantically meaningful chunks, embeds them with OpenAI `text-embedding-3-small`, and stores them in FAISS
2. **FAISS retriever** — at query time, embeds the question and does cosine similarity search to find the top-5 most relevant spec chunks
3. **LangChain RAG chain** — feeds those chunks as context to GPT-4 with a FIX-specific system prompt and returns a grounded answer + source attribution

---

## The Key Innovation: FIX-Aware Chunking

This is where most RAG tutorials go wrong for domain-specific documentation.

Standard recursive text splitting — the kind LangChain ships by default — would happily split this:

```
Tag 49 (SenderCompID) [STRING] — Assigned value used to identify
  the firm sending the message. Required in every FIX message.
```

...right in the middle, putting the tag header in one chunk and the description in another. Now when a user asks "What is tag 49?", the retriever might return the description without the tag name, or the tag name without the description. The answer degrades.

For FIX Protocol documentation, I implemented three specialized chunking strategies that run in priority order:

### Strategy 1: Tag/Field Definition Chunks

Every tag definition becomes one self-contained chunk:

```
Tag 49 (SenderCompID) [STRING] — Assigned value used to identify
firm sending message. Required in every FIX message.
```

Metadata captured: `tag_number=49`, `tag_name=SenderCompID`, `version=FIX 4.2`, `source_file=spec.txt`

### Strategy 2: Message Block Chunks

Each FIX message type (NewOrderSingle, ExecutionReport, etc.) and all its fields stay together:

```
NewOrderSingle (D):
Required fields:
- 11 (ClOrdID) [STRING] — Unique identifier for order
- 55 (Symbol) [STRING] — Ticker symbol
- 54 (Side) [CHAR] — 1=Buy, 2=Sell
- 60 (TransactTime) [UTCTIMESTAMP]
- 40 (OrdType) [CHAR] — 1=Market, 2=Limit
```

Metadata: `message_name=NewOrderSingle`, `message_type=D`, `version=FIX 4.2`

### Strategy 3: Section/Narrative Chunks

Remaining prose (session establishment rules, data type descriptions, workflow explanations) is split at 800-character boundaries with 200-character overlap — the same sliding window used in production RAG systems.

This three-strategy approach means:
- Tag lookups return the complete tag definition
- Message queries return the full field list
- Workflow questions return the relevant narrative section
- Every chunk carries metadata for source attribution

---

## How Hallucination Is Prevented

Four layers working together:

**1. Temperature = 0**
The LLM generates deterministically. No creative extrapolation, no paraphrasing that accidentally changes "1=Buy" to "0=Buy".

**2. Grounded system prompt**
```
You are a senior FIX Protocol expert.
Answer ONLY from the provided context. If the context does not 
contain enough information, say so explicitly.
NEVER hallucinate tag numbers, field names, or message types.
Always cite the spec version and section.
```

**3. Few-shot examples in the prompt**
Five Q&A pairs demonstrate exactly what a good grounded answer looks like — tag lookup, message workflow, session establishment, order cancel, reject handling. The model learns the citation format from examples, not instructions alone.

**4. Source attribution on every response**
Every answer comes with the exact chunks used and their similarity scores:
```
SOURCES:
  [1] Tag 49 (SenderCompID) — FIX 4.2 | score=0.962
  [2] Standard Header — FIX 4.2 | score=0.881
```

If the score is low (< 0.7), the model says it doesn't have enough information rather than guessing.

---

## Seeing It in Action

### Tag Lookup

```
$ python scripts/query.py "What is tag 49?"

ANSWER:
Tag 49 is SenderCompID (type: STRING). It contains the assigned 
value used to identify the firm sending the message. It is a 
required header field present in every FIX message.
[FIX 4.2, Section 3 — Standard Header]

SOURCES:
  [1] Tag 49 (SenderCompID) — FIX 4.2 | score=0.962
  [2] Standard Header — FIX 4.2 | score=0.881
```

### Order Cancellation Workflow

```
$ python scripts/query.py "How do I cancel an existing order?"

ANSWER:
Send an OrderCancelRequest (MsgType=F) referencing the original order:
- 11 ClOrdID — new unique cancel request ID
- 41 OrigClOrdID — ClOrdID of the order to cancel
- 55 Symbol — must match the original order
- 54 Side — must match the original order
- 60 TransactTime — time of cancel request

The broker responds with ExecutionReport (8) where OrdStatus (39)=4 
(Canceled) on success, or OrderCancelReject (9) on failure.
[FIX 4.2, Section 4.7 — Order Cancel Request]

SOURCES:
  [1] OrderCancelRequest (F) — FIX 4.2 | score=0.941
  [2] ExecutionReport (8) — FIX 4.2 | score=0.876
```

### Session Reject Debugging

```
$ python scripts/query.py "What does SessionRejectReason=5 mean?"

ANSWER:
SessionRejectReason=5 means ValueOutOfRange. This indicates that 
a field value in the rejected message was outside the valid range 
for that tag. Common causes: a price or quantity field with a 
negative value, or an enum field with an unrecognized code.
[FIX 4.2, Section 3.3 — Reject, Tag 373]
```

That last one would have taken 15 minutes to find in the spec. It took 2 seconds.

---

## Who This Is For

### Financial Technology Engineers

Building a FIX engine or integrating with a broker's API? The system answers:
- "Which tags are required vs optional in ExecutionReport?"
- "What's the valid range for OrdType?"
- "How does ResendRequest work when there's a sequence gap?"
- "What's the difference between ExecType and ExecTransType?"

### Client Onboarding Teams

When a new firm connects to your platform, they have hundreds of protocol questions. This system handles the tier-1 queries automatically:
- "What message do I send to modify an order?"
- "How do I interpret OrdStatus in an ExecutionReport?"
- "Why am I getting a SessionRejectReason=1?"

### Compliance and QA Teams

Certifying a FIX implementation? Ask the system to confirm exactly what fields are required for a given message type, then validate your implementation against it.

### Junior Engineers

The FIX spec is a wall of text. This system gives juniors a way to ask "dumb questions" without interrupting senior engineers, with answers that cite the exact spec section they can read for deeper context.

---

## Technical Stack

| Component | Choice | Why |
|-----------|--------|-----|
| Vector store | FAISS `IndexFlatIP` | Protocol spec corpus fits in memory; flat index avoids quantization errors that could mis-rank exact tag matches |
| Embeddings | `text-embedding-3-small` | 1536 dims, excellent retrieval quality, $0.02/1M tokens — cost-effective for repeated ingestion |
| Normalization | L2 before FAISS | Enables cosine similarity via dot product; no separate normalization step at query time |
| LLM | GPT-4, temp=0 | Deterministic output for factual protocol queries |
| Orchestration | LangChain | ConversationalRetrievalChain supports multi-turn Q&A for follow-up questions |
| API | FastAPI | Session-aware `/query` endpoint, file-upload `/ingest`, plus `/health` |

---

## Getting Started

### 1. Clone and install

```bash
git clone https://github.com/ashishkumar2/fix-rag-engine
cd fix-rag-engine
pip install -r requirements.txt
cp .env.example .env
# Add your OPENAI_API_KEY to .env
```

### 2. Ingest the bundled sample corpus

The repo includes a FIX 4.2 excerpt with 150+ tag definitions and 5 message specs — no external PDFs needed to try it out.

```bash
python scripts/ingest.py
# Indexed 200+ chunks → data/index/fix.index
```

### 3. Ask questions

```bash
# Single question
python scripts/query.py "What fields are required in a NewOrderSingle?"

# Interactive REPL (supports follow-up questions)
python scripts/query.py
```

### 4. Or use the REST API

```bash
uvicorn src.api.app:app --reload

curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "How does a FIX session logon work?"}'
```

### Adding Your Own FIX Spec Documents

Drop PDFs, XMLs (FIX Repository format), or text files into `data/raw/` and re-ingest:

```bash
python scripts/ingest.py --source data/raw/
```

The chunker handles all three formats automatically.

---

## Extending to Other Protocol Versions

The chunking strategy is pattern-based (regex on tag and message headers), so it works across FIX 4.x, 5.0, and FIXT 1.1 without modification. Ingest multiple spec versions together — the metadata tracks which version each chunk came from, and the LLM can answer version-specific questions like "Does FIX 4.2 support tag 370?"

---

## What's Next

A few directions I'm exploring:

- **Multi-version conflict detection** — flag when the same tag behaves differently across versions
- **Integration test validator** — given a FIX message log, check it against the spec automatically
- **Broker-specific extension support** — most brokers publish custom tag dictionaries; the ingest pipeline can index those too
- **Embedding cache** — avoid re-embedding unchanged spec sections on re-ingest

---

## The Source Code

Everything is open source: **[github.com/ashishkumar2/fix-rag-engine](https://github.com/ashishkumar2/fix-rag-engine)**

The repo includes:
- Full source with inline documentation
- Bundled FIX 4.2 sample corpus (demo without any external files)
- Unit tests (no API key required) and integration tests
- FastAPI REST interface with OpenAPI docs at `/docs`
- `CLAUDE.md` for contributors

If you're working with FIX Protocol and this saves you time, give it a star. If you extend it for your own broker's custom tags or a specific FIX version, a PR is very welcome.

---

*Built with Python · FAISS · LangChain · OpenAI Embeddings*

*If you found this useful, follow me for more posts on financial technology engineering, RAG systems, and AI-powered developer tooling.*
