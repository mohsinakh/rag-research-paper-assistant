"""FastAPI service exposing the hybrid RAG pipeline.

Endpoints:
  GET  /health           liveness + index stats
  POST /query            hybrid retrieval + LLM synthesis
  POST /reindex          rebuild the index from data/papers
"""

from __future__ import annotations

import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.config import settings
from app.embeddings import embed_query, embed_texts
from app.ingest import SUPPORTED_EXTENSIONS, chunk_corpus, load_corpus
from app.retrieval import HybridRetriever
from app.synthesis import synthesize

retriever: HybridRetriever | None = None


def build_retriever() -> HybridRetriever:
    docs = load_corpus()
    if not docs:
        raise RuntimeError(f"No documents found in {settings.data_dir}")
    chunks = chunk_corpus(docs)
    embeddings = embed_texts([c.text for c in chunks])
    r = HybridRetriever(chunks, embeddings)
    r.save(settings.index_dir)
    return r


@asynccontextmanager
async def lifespan(app: FastAPI):
    global retriever
    index_dir = settings.index_dir
    if (index_dir / "dense.faiss").exists() and (index_dir / "chunks.pkl").exists():
        retriever = HybridRetriever.load(index_dir)
    else:
        retriever = build_retriever()
    yield


app = FastAPI(
    title="RAG Research Paper Assistant",
    description="Hybrid retrieval (FAISS dense + BM25 keyword) over academic papers with LLM synthesis.",
    version="1.0.0",
    lifespan=lifespan,
)


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3)
    top_k: int | None = Field(None, ge=1, le=20)


class SourceChunk(BaseModel):
    source: str
    text: str
    score: float
    dense_rank: int | None
    bm25_rank: int | None


class QueryResponse(BaseModel):
    answer: str
    mode: str
    sources: list[SourceChunk]
    latency_ms: float


@app.get("/health")
def health():
    return {
        "status": "ok",
        "chunks_indexed": len(retriever.chunks) if retriever else 0,
        "embedding_model": settings.embedding_model,
        "llm_backend": "claude" if settings.anthropic_api_key else "ollama",
        "supported_formats": sorted(SUPPORTED_EXTENSIONS),
    }


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest):
    if retriever is None:
        raise HTTPException(status_code=503, detail="Index not loaded")
    start = time.perf_counter()
    results = retriever.search(
        req.question, embed_query(req.question), k=req.top_k or settings.top_k
    )
    answer, mode = synthesize(req.question, results)
    latency_ms = (time.perf_counter() - start) * 1000
    return QueryResponse(
        answer=answer,
        mode=mode,
        sources=[
            SourceChunk(
                source=r.chunk.source,
                text=r.chunk.text,
                score=r.score,
                dense_rank=r.dense_rank,
                bm25_rank=r.bm25_rank,
            )
            for r in results
        ],
        latency_ms=round(latency_ms, 1),
    )


@app.post("/reindex")
def reindex():
    global retriever
    try:
        retriever = build_retriever()
    except RuntimeError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {"status": "reindexed", "chunks_indexed": len(retriever.chunks)}
