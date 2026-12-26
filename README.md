# RAG Research Paper Assistant

Ask questions about a folder of papers and get answers that cite their sources. It is a FastAPI service that searches by meaning (**FAISS**) and by exact keyword (**BM25**), merges the two rankings, and asks an LLM to answer only from what was found.

It can run entirely on your machine with local embeddings and Ollama, or use the Claude API if you add a key.

## Why search twice?

Each method misses what the other finds.

| The question | Meaning (embeddings) | Keywords (BM25) |
|---|---|---|
| Is worded differently from the paper | Finds it | Often misses it |
| Contains an exact term, acronym or parameter such as `k1` | Can miss it | Finds it |

Every result shows its rank in both searches, so you can see which one found it.

## Quickstart

You need Python 3.10 or later and, for a local model, [Ollama](https://ollama.com).

```bash
git clone https://github.com/mohsinakh/rag-research-paper-assistant.git
cd rag-research-paper-assistant
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

ollama pull llama3.1              # and keep Ollama running
uvicorn app.main:app
```

The first start downloads the embedding model and indexes four short sample documents. After that, open **http://localhost:8000/docs** to try it in the browser, or ask from the terminal:

```bash
curl -s localhost:8000/query \
  -H 'Content-Type: application/json' \
  -d '{"question": "What do k1 and b do in BM25?", "top_k": 3}'
```

The response has this shape (the values are examples):

```json
{
  "answer": "k1 controls ... [source: bm25_sparse_retrieval.txt]",
  "mode": "ollama",
  "sources": [
    {
      "source": "bm25_sparse_retrieval.txt",
      "text": "...",
      "score": 0.0164,
      "dense_rank": 0,
      "bm25_rank": 0
    }
  ],
  "latency_ms": 2140.5
}
```

Ranks start at 0. A `null` rank means that search did not return the passage.

To use the Claude API instead of Ollama, run `cp .env.example .env` and set `ANTHROPIC_API_KEY`. Ollama is still used if that call fails.

## Use your own papers

1. Put the files in `data/papers/`. Subfolders are not read.
2. Rebuild the index with `curl -X POST localhost:8000/reindex`.

| Type | Extensions |
|---|---|
| PDF and Word | `.pdf` `.docx` |
| Web and text | `.html` `.htm` `.md` `.markdown` `.txt` |
| Data | `.csv` `.tsv` `.json` |
| Academic markup | `.tex` `.rst` |

A file that cannot be read is skipped with a message, so it does not stop the others. Scanned PDFs need text recognition first, because only embedded text is read.

## How it works

```text
your papers ─► extract text ─► chunks of 800 characters, 120 overlapping
                                   │
                     ┌─────────────┴─────────────┐
                     ▼                           ▼
             MiniLM embeddings              BM25 keywords
              in a FAISS index
                     │                           │
question ───────────►└────► reciprocal rank ◄────┘
                               fusion
                                 │ best passages
                                 ▼
                   Claude, or Ollama if there is no key
                                 │
                                 ▼
                    answer with [source: file] citations
```

The two searches score on different scales, so the scores cannot simply be added. Reciprocal rank fusion uses positions instead:

```text
score = w / (60 + dense_rank + 1) + (1 - w) / (60 + bm25_rank + 1)      w = 0.5
```

If no LLM can be reached, `/query` still answers with the passages it found and sets `mode` to `"unavailable"`.

## API

| Endpoint | What it does |
|---|---|
| `POST /query` | Answers a question. `top_k` is optional, from 1 to 20 |
| `POST /reindex` | Rebuilds the index from `data/papers/` |
| `GET /health` | Number of chunks, models in use and supported file types |

## Settings

Set these in `.env` or the environment. The full list is in [`app/config.py`](app/config.py).

| Variable | Default | Purpose |
|---|---|---|
| `ANTHROPIC_API_KEY` | empty | Turns on the Claude API |
| `LLM_MODEL` | `claude-opus-4-8` | Model used with that key |
| `OLLAMA_MODEL` | `llama3.1` | Local model |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Where Ollama is running |
| `TOP_K` | `5` | Passages given to the LLM |
| `DENSE_WEIGHT` | `0.5` | Above 0.5 favours meaning, below favours keywords |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `800` / `120` | In characters. Reindex after changing them |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Reindex after changing it |

## Tests

```bash
python -m pytest
```

Five tests cover chunking, keyword search, fusion, and saving and loading the index. They use made-up embeddings, so they need no model download and finish in seconds. They do not measure the quality of the answers.

## Known limits

- Citations come from the prompt. The service does not check that each one supports its claim.
- Citations name the file, not the page.
- There is no login or rate limit, so do not put it on the open internet as it is.
- `/reindex` embeds everything again, which takes a while for a large collection.

For a much larger collection, the parts to change first are the exact FAISS index (to HNSW or IVF), in-memory BM25 (to a search engine such as OpenSearch) and the full reindex (to one that only processes changed files). Reranking the merged results with a cross-encoder is the next step for quality.

## Project layout

```text
app/
  main.py          the three endpoints
  ingest.py        file loaders and chunking
  embeddings.py    sentence-transformers
  retrieval.py     FAISS, BM25 and rank fusion
  synthesis.py     the prompt, Claude and Ollama
  config.py        settings
scripts/build_index.py    builds the index without starting the server
data/papers/              sample documents, and yours
tests/                    offline tests
```

---

[Mohsin Abbas](https://github.com/mohsinakh) · [Portfolio](https://mohsinkhan.online) · [LinkedIn](https://www.linkedin.com/in/mohsin-abbas-7252b126b)
