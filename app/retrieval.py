"""Hybrid retrieval: FAISS dense vector search + BM25 keyword search,
fused with Reciprocal Rank Fusion (RRF).
"""

from __future__ import annotations

import pickle
import re
from dataclasses import dataclass
from pathlib import Path

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from app.config import settings
from app.ingest import Chunk

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


@dataclass
class RetrievalResult:
    chunk: Chunk
    score: float
    dense_rank: int | None
    bm25_rank: int | None


class HybridRetriever:
    def __init__(self, chunks: list[Chunk], embeddings: np.ndarray):
        self.chunks = chunks
        dim = embeddings.shape[1]
        # Embeddings are L2-normalized, so inner product == cosine similarity.
        self.faiss_index = faiss.IndexFlatIP(dim)
        self.faiss_index.add(embeddings.astype(np.float32))
        self.bm25 = BM25Okapi([tokenize(c.text) for c in chunks])

    def dense_search(self, query_embedding: np.ndarray, k: int) -> list[int]:
        _, ids = self.faiss_index.search(
            query_embedding.astype(np.float32).reshape(1, -1), k
        )
        return [int(i) for i in ids[0] if i != -1]

    def bm25_search(self, query: str, k: int) -> list[int]:
        scores = self.bm25.get_scores(tokenize(query))
        ranked = np.argsort(scores)[::-1][:k]
        return [int(i) for i in ranked if scores[i] > 0]

    def search(
        self, query: str, query_embedding: np.ndarray, k: int | None = None
    ) -> list[RetrievalResult]:
        k = k or settings.top_k
        # Over-fetch from each retriever so fusion has candidates to work with.
        pool = max(k * 3, 10)
        dense_ids = self.dense_search(query_embedding, pool)
        bm25_ids = self.bm25_search(query, pool)

        dense_rank = {cid: r for r, cid in enumerate(dense_ids)}
        bm25_rank = {cid: r for r, cid in enumerate(bm25_ids)}

        # Weighted Reciprocal Rank Fusion.
        fused: dict[int, float] = {}
        for cid, r in dense_rank.items():
            fused[cid] = fused.get(cid, 0.0) + settings.dense_weight / (
                settings.rrf_k + r + 1
            )
        for cid, r in bm25_rank.items():
            fused[cid] = fused.get(cid, 0.0) + (1 - settings.dense_weight) / (
                settings.rrf_k + r + 1
            )

        top = sorted(fused.items(), key=lambda x: x[1], reverse=True)[:k]
        return [
            RetrievalResult(
                chunk=self.chunks[cid],
                score=score,
                dense_rank=dense_rank.get(cid),
                bm25_rank=bm25_rank.get(cid),
            )
            for cid, score in top
        ]

    # --- persistence ---

    def save(self, index_dir: Path) -> None:
        index_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.faiss_index, str(index_dir / "dense.faiss"))
        with open(index_dir / "chunks.pkl", "wb") as f:
            pickle.dump(self.chunks, f)

    @classmethod
    def load(cls, index_dir: Path) -> "HybridRetriever":
        with open(index_dir / "chunks.pkl", "rb") as f:
            chunks = pickle.load(f)
        retriever = cls.__new__(cls)
        retriever.chunks = chunks
        retriever.faiss_index = faiss.read_index(str(index_dir / "dense.faiss"))
        retriever.bm25 = BM25Okapi([tokenize(c.text) for c in chunks])
        return retriever
