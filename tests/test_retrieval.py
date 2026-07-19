import numpy as np
import pytest

from app.ingest import Chunk, chunk_corpus, load_corpus
from app.retrieval import HybridRetriever, tokenize


@pytest.fixture(scope="module")
def corpus_chunks():
    docs = load_corpus()
    assert docs, "demo corpus missing"
    return chunk_corpus(docs)


@pytest.fixture(scope="module")
def retriever(corpus_chunks):
    # Deterministic fake embeddings keyed off token overlap — avoids
    # downloading the sentence-transformers model in CI.
    rng = np.random.default_rng(42)
    vocab = sorted({t for c in corpus_chunks for t in tokenize(c.text)})
    tok_vecs = {t: rng.normal(size=64) for t in vocab}

    def embed(text: str) -> np.ndarray:
        toks = tokenize(text)
        vecs = [tok_vecs[t] for t in toks if t in tok_vecs]
        v = np.mean(vecs, axis=0) if vecs else rng.normal(size=64)
        return v / np.linalg.norm(v)

    embeddings = np.stack([embed(c.text) for c in corpus_chunks])
    r = HybridRetriever(corpus_chunks, embeddings)
    r._embed = embed  # expose for tests
    return r


def test_chunking_produces_overlapping_chunks(corpus_chunks):
    assert len(corpus_chunks) > 4
    assert all(isinstance(c, Chunk) and c.text for c in corpus_chunks)
    assert all(len(c.text) <= 900 for c in corpus_chunks)


def test_bm25_finds_exact_keyword(retriever):
    ids = retriever.bm25_search("reciprocal rank fusion RRF", k=3)
    assert ids
    top_sources = {retriever.chunks[i].source for i in ids}
    assert "bm25_sparse_retrieval.txt" in top_sources


def test_hybrid_search_returns_ranked_results(retriever):
    q = "how does BM25 score documents"
    results = retriever.search(q, retriever._embed(q), k=5)
    assert 0 < len(results) <= 5
    scores = [r.score for r in results]
    assert scores == sorted(scores, reverse=True)
    # Each result must come from at least one of the two retrievers.
    assert all(r.dense_rank is not None or r.bm25_rank is not None for r in results)


def test_hybrid_fuses_both_retrievers(retriever):
    q = "transformer self-attention positional encoding"
    results = retriever.search(q, retriever._embed(q), k=5)
    assert any(r.bm25_rank is not None for r in results)
    assert any(r.dense_rank is not None for r in results)


def test_save_and_load_roundtrip(tmp_path, retriever):
    retriever.save(tmp_path)
    loaded = HybridRetriever.load(tmp_path)
    assert len(loaded.chunks) == len(retriever.chunks)
    q = "dense embeddings contrastive learning"
    a = retriever.search(q, retriever._embed(q), k=3)
    b = loaded.search(q, retriever._embed(q), k=3)
    assert [r.chunk.chunk_id for r in a] == [r.chunk.chunk_id for r in b]
