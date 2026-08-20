# 🥗 TokenDiet RAG — Adaptive Context Compression Middleware

> Retrieve → Compress → Answer: Send only what matters to the LLM.

TokenDiet RAG is an MVP middleware that compresses retrieved RAG context *before* sending it to an LLM, reducing input tokens while preserving key evidence (numbers, dates, units, negations, technical terms).

---

## 📐 Architecture

```
User Question
     │
     ▼
[Embedding] ──▶ [pgvector retrieval] ──▶ Original Context
                                               │
                                     [Compression Gate]
                                       (skip if short)
                                               │
                                    [Sentence Scorer]
                                   (overlap + cosine + bonus)
                                               │
                                    [Quality Guardian]
                                    (fallback if invalid)
                                               │
                                         Final Context
                                               │
                                      [LLM / Demo Mode]
                                               │
                                           Answer + Metrics
```

---

## 🛠 Prerequisites

| Tool | Minimum version |
|------|----------------|
| Python | 3.10+ |
| Docker Desktop | 4.x |
| Docker Compose | v2 |

---

## 🚀 Quick Start

### 1. Start PostgreSQL with pgvector

```powershell
# Windows PowerShell
cd "C:\Users\mahesh patil\tokendiet"
docker compose up -d

# Verify it is running
docker compose ps
```

```bash
# macOS / Linux
cd ~/tokendiet
docker compose up -d
docker compose ps
```

### 2. Create a Python virtual environment

```powershell
# Windows PowerShell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

```bash
# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Python dependencies

```powershell
pip install --upgrade pip
pip install -r backend\requirements.txt
```

```bash
pip install --upgrade pip
pip install -r backend/requirements.txt
```

> ⚠️ The first install downloads the `all-MiniLM-L6-v2` embedding model (~90 MB).  
> This is a one-time operation; it is cached locally by sentence-transformers.

### 4. Configure environment variables

```powershell
Copy-Item .env.example .env
```

```bash
cp .env.example .env
```

Edit `.env` if you want to change any defaults.  
**Leave `OPENAI_API_KEY` blank** to run in DEMO_MODE without any external calls.

### 5. Start the FastAPI backend

```powershell
# From the project root (not inside backend/)
uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
```

```bash
uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
```

### 6. Open the frontend

Open your browser at: **http://localhost:8000**

The frontend is served automatically by FastAPI — no separate web server needed.

---

## 📄 Uploading a sample document

1. Open http://localhost:8000
2. Click the drop-zone or drag a PDF/TXT file onto it.
3. Click **Upload & Index**.
4. Wait for the "N chunks created" confirmation.

---

## 🔍 Running a query

1. Type your question in the **Ask a Question** box.
2. Choose a compression mode:
   - **Auto** — compress only if context exceeds threshold (recommended)
   - **Always compress** — always apply compression
   - **Bypass** — baseline mode, no compression
3. Click **Ask** (or `Ctrl+Enter`).
4. Review the answer, metrics, and context comparison panels.

### Running a comparison

Click **Run Comparison** to send the same query through both the Baseline and TokenDiet pipelines and compare token counts and latency side-by-side.

---

## 🧪 Running tests

```powershell
# From the project root with .venv active
pytest tests/ -v
```

```bash
pytest tests/ -v
```

Expected output:

```
tests/test_compressor.py::TestTokenCounting::test_empty_string     PASSED
tests/test_compressor.py::TestTokenCounting::test_single_word      PASSED
... (all tests should pass) ...
```

---

## 🔬 DEMO_MODE explained

When `OPENAI_API_KEY` is **not set** (the default):

- The application runs entirely locally.
- No external API calls are made.
- Answers are generated deterministically from the top selected sentences.
- Every response is labelled: `[Demo answer generated without an external LLM]`
- All metrics (token counts, latency, compression ratio) are real and measured.

To enable real LLM answers, add your key to `.env`:

```env
OPENAI_API_KEY=sk-...
OPENAI_MODEL=gpt-4o-mini
```

Then restart the backend.

---

## 🏗 Project structure

```
tokendiet/
├── backend/
│   ├── __init__.py
│   ├── main.py          ← FastAPI app, all routes
│   ├── config.py        ← Settings from env vars
│   ├── database.py      ← psycopg2 connection pool
│   ├── models.py        ← Python dataclasses
│   ├── schemas.py       ← Pydantic request/response schemas
│   ├── embedding.py     ← Singleton SentenceTransformer
│   ├── ingestion.py     ← PDF/TXT extraction + chunking
│   ├── retrieval.py     ← pgvector cosine search
│   ├── compressor.py    ← Sentence scoring + compression gate
│   ├── metrics.py       ← Token counting + latency helpers
│   ├── llm.py           ← OpenAI / demo mode answer generator
│   └── requirements.txt
├── frontend/
│   ├── index.html       ← Single-page dashboard
│   ├── app.js           ← Vanilla JS logic
│   └── styles.css       ← Dark glassmorphism design
├── sql/
│   └── init.sql         ← DB schema + pgvector extension
├── tests/
│   └── test_compressor.py
├── docker-compose.yml
├── .env.example
└── README.md
```

---

## ⚙️ Environment variables reference

| Variable | Default | Description |
|----------|---------|-------------|
| `DATABASE_URL` | `postgresql://tokendiet:tokendiet_pass@localhost:5432/tokendiet_db` | PostgreSQL DSN |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Local embedding model |
| `EMBEDDING_DIM` | `384` | Vector dimension (must match model) |
| `COMPRESSION_THRESHOLD` | `600` | Min tokens before compression kicks in |
| `OPENAI_API_KEY` | *(blank)* | Optional — enables real LLM answers |
| `OPENAI_MODEL` | `gpt-4o-mini` | OpenAI model name |
| `CROSS_ENCODER_ENABLED` | `false` | Enable cross-encoder reranking |
| `APP_PORT` | `8000` | Backend port |
| `DEBUG` | `false` | Enable uvicorn hot-reload |

---

## 🔗 API endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/api/health` | DB status, mode, embedding model |
| `POST` | `/api/upload` | Upload PDF/TXT, index chunks |
| `POST` | `/api/query` | RAG query with optional compression |
| `POST` | `/api/compare` | Run baseline + TokenDiet side-by-side |

Full interactive docs at: http://localhost:8000/docs

---

## ⚠️ Known limitations

1. **Token counting is approximate** — Uses whitespace splitting. For exact counts, replace `count_tokens()` in `metrics.py` with tiktoken.
2. **No authentication** — This is a demo; add OAuth/API keys for production.
3. **Single-node embedding** — The embedding model runs in the same process as the API. For high-throughput, move to a separate embedding service.
4. **Exact vector search** — Uses exact cosine similarity (no IVFFlat index). Fine for <100k chunks; add an index for larger datasets.
5. **English-only sentence splitter** — The regex splitter works best for English text.
6. **No streaming** — LLM responses are returned as complete JSON, not streamed.

---

## 🔭 Future extensions (TODOs)

| Feature | Location | Status |
|---------|----------|--------|
| **Firecrawl** URL ingestion | `ingestion.py` | Stub comment |
| **Mem0** memory retrieval | `retrieval.py` | Stub comment |
| **OCR / Image captioning** | `ingestion.py` | Stub comment |
| **Cross-Encoder reranking** | `embedding.py`, `compressor.py` | Disabled flag |
| **Hybrid search** (BM25 + vector) | `retrieval.py` | Placeholder function |
| **Anthropic / Gemini** providers | `llm.py` | TODO comment |
| **Streaming responses** | `main.py` | Not implemented |

---

## 📊 How compression works

1. **Gate** — If context is < 600 tokens or has < 2 sentences, skip compression entirely.
2. **Score each sentence** using:
   - Query-term word overlap (35%)
   - Cosine similarity to query embedding (40%)
   - Evidence bonuses: numbers (+15%), dates (+10%), units (+10%), negations (+12%)
   - Technical term bonus (query terms > 5 chars)
3. **Select** highest-scoring sentences greedily up to `max_context_tokens`.
4. **Deduplicate** — skip sentences with cosine similarity > 0.88 to already-selected ones.
5. **Restore** original document order.
6. **Validate** — Quality Guardian checks that query terms, numbers, and key context are preserved. Falls back to full context if not.
