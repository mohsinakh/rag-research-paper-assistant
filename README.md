# RAG-Based Research Paper Assistant

**Hybrid retrieval-augmented generation over academic papers — FAISS dense
vector search + BM25 keyword retrieval fused with Reciprocal Rank Fusion,
served as a production-style FastAPI service with grounded, citation-forcing
LLM synthesis.**

Runs fully offline out of the box (local embeddings + local Ollama LLM), or
against the Claude API when a key is provided.

---

## Why hybrid retrieval?

Dense and sparse retrieval fail in complementary ways:

| Query type | Dense (embeddings) | BM25 (keywords) |
|---|---|---|
| Paraphrase / semantic ("how do models forget less?") | ✅ strong | ❌ vocabulary mismatch |
| Exact terms — model names, acronyms, parameters ("k1 in BM25") | ❌ token-insensitive | ✅ strong |
| Rare entities / out-of-domain vocabulary | ❌ unseen in training | ✅ exact match |

Fusing both rankers supplies more reliably relevant context to the LLM, which
directly reduces hallucination: the generator is instructed to answer **only**
from retrieved passages and cite every claim inline as `[source: filename]`.

## Architecture

```
data/papers (PDF, DOCX, HTML, MD, TXT, CSV, JSON, TeX, RST)
        │
        │  per-format loaders (pypdf, python-docx, BeautifulSoup, ...)
        │  + LangChain RecursiveCharacterTextSplitter (800 chars, 120 overlap)
        ▼
     chunks ──► sentence-transformers (all-MiniLM-L6-v2, L2-normalized)
        │              │
        │              ▼
        │        FAISS IndexFlatIP  (inner product == cosine)
        │
        └──────► BM25Okapi inverted keyword scoring
                       │
   query ──► dense top-k ┐
        └──► bm25  top-k ┴──► weighted Reciprocal Rank Fusion ──► top-k chunks
                                              │
                                              ▼
                        LLM synthesis with [source: file] citations
                        Claude (if API key) ──else──► local Ollama (llama3.1)
```

**Fusion formula** (no score normalization needed — RRF works on ranks):

```
score(chunk) = w_dense / (k + rank_dense + 1) + (1 - w_dense) / (k + rank_bm25 + 1)
```

Defaults: `k = 60`, `w_dense = 0.5`, both retrievers over-fetch 3× before
fusion. All tunable via environment variables (`app/config.py`).

## Tech stack

| Layer | Choice | Why |
|---|---|---|
| API | FastAPI + Pydantic | typed request/response models, auto OpenAPI docs |
| Dense index | FAISS `IndexFlatIP` | exact cosine search; swaps to HNSW/IVF at scale |
| Sparse index | rank-bm25 (`BM25Okapi`) | strong lexical baseline, zero infra |
| Embeddings | sentence-transformers MiniLM | local, free, 384-dim, fast on CPU |
| Chunking | LangChain `RecursiveCharacterTextSplitter` | paragraph-aware overlapping windows |
| Ingestion | pypdf, python-docx, BeautifulSoup | per-format loader registry |
| Synthesis | Claude API → Ollama fallback | grounded generation, offline-capable |

## Supported file formats

Drop files into `data/papers/` and hit `POST /reindex`:

| Format | Extensions | Loader |
|---|---|---|
| PDF | `.pdf` | pypdf page-text extraction |
| Word | `.docx` | python-docx — paragraphs + tables |
| HTML | `.html` `.htm` | BeautifulSoup, scripts/nav/footer stripped |
| Markdown / text | `.md` `.markdown` `.txt` | raw text |
| Tabular | `.csv` `.tsv` | raw text (rows chunk naturally) |
| JSON | `.json` | flattened to `key: value` lines |
| Academic markup | `.tex` `.rst` | raw text |

Unreadable or unsupported files are skipped with a logged warning — one bad
file never fails the index build. `GET /health` reports the live format list.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# LLM backend — either works:
#   a) local Ollama (default):  ollama serve && ollama pull llama3.1
#   b) Claude API:              cp .env.example .env  # add ANTHROPIC_API_KEY

# Build the index (also happens automatically on first server start)
python scripts/build_index.py

# Run the service
uvicorn app.main:app --reload
```

Interactive API docs: `http://localhost:8000/docs`

## API

### `POST /query`

```bash
curl -s localhost:8000/query \
  -H 'Content-Type: application/json' \
  -d '{"question": "Why does hybrid retrieval reduce hallucinations?", "top_k": 5}'
```

```json
{
  "answer": "...grounded answer with [source: ...] citations...",
  "mode": "ollama",
  "sources": [
    {"source": "bm25_sparse_retrieval.txt", "text": "...", "score": 0.016,
     "dense_rank": 0, "bm25_rank": 2}
  ],
  "latency_ms": 312.4
}
```

- `mode` — which backend answered: `"claude"`, `"ollama"`, or `"unavailable"`
  (no backend reachable; sources still returned).
- Every source reports its `dense_rank` **and** `bm25_rank`, so you can see
  which retriever surfaced each passage — useful for debugging fusion weights.

### `GET /health` — index stats, embedding model, active LLM backend, supported formats

### `POST /reindex` — full rebuild from `data/papers/` after adding documents

## Engineering decisions

- **RRF over score interpolation** — cosine similarities and BM25 scores live
  on incomparable scales; rank-based fusion sidesteps normalization entirely.
- **L2-normalized embeddings + `IndexFlatIP`** — makes inner product equal
  cosine similarity; exact search keeps evaluation honest at demo scale.
- **Grounding + citation-forcing prompt** — the LLM must answer only from
  retrieved context and cite per-claim; refuses when context lacks the answer.
- **Graceful degradation** — Claude → Ollama → structured error with sources.
  The service never 500s because an LLM is down.
- **Loader registry** — adding a file format is one function + one dict entry.
- **Offline test suite** — tests use deterministic synthetic embeddings, so CI
  never downloads a model and runs in seconds.

## Scaling path

Current implementations are deliberately simple and correct; each swaps
behind the same `HybridRetriever` interface:

| Bottleneck (at ~1M+ chunks) | Swap |
|---|---|
| Full re-embed on every reindex | file-hash incremental indexing, `faiss.add()` append |
| Exact `IndexFlatIP` search | `IndexHNSWFlat` / `IndexIVFFlat` / `IVFPQ` compression |
| Pure-Python BM25 (O(N)/query) | SQLite FTS5, Tantivy, or OpenSearch |
| Blocking in-request reindex | background build + atomic blue-green index swap |
| Single-stage retrieval quality | cross-encoder reranking of the fused top-50 |
| FAISS + pickle persistence | Qdrant / pgvector (upserts, filters, native hybrid) |

## Tests

```bash
pytest
```

Covers chunking, BM25 exact-keyword recall, hybrid fusion ranking, both-ranker
participation, and index save/load round-trip — all offline.

## Project layout

```
app/
  main.py        FastAPI service (/query, /health, /reindex)
  ingest.py      multi-format loaders + chunking
  embeddings.py  sentence-transformers wrapper
  retrieval.py   FAISS + BM25 + RRF hybrid retriever, index persistence
  synthesis.py   LLM synthesis (Claude -> Ollama fallback) with citations
  config.py      env-driven settings
scripts/
  build_index.py offline index build
data/papers/     demo corpus (drop your own files here)
tests/           offline retrieval tests
```
# RAG-Research-Paper-Assistant
