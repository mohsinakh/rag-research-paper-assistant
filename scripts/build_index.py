"""Build the hybrid index from data/papers and save it to index/.

Usage: python scripts/build_index.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import settings
from app.embeddings import embed_texts
from app.ingest import chunk_corpus, load_corpus
from app.retrieval import HybridRetriever


def main() -> None:
    docs = load_corpus()
    if not docs:
        sys.exit(f"No documents found in {settings.data_dir}")
    print(f"Loaded {len(docs)} documents: {', '.join(docs)}")

    chunks = chunk_corpus(docs)
    print(f"Split into {len(chunks)} chunks (size={settings.chunk_size}, overlap={settings.chunk_overlap})")

    embeddings = embed_texts([c.text for c in chunks])
    print(f"Embedded with {settings.embedding_model} -> shape {embeddings.shape}")

    retriever = HybridRetriever(chunks, embeddings)
    retriever.save(settings.index_dir)
    print(f"Index saved to {settings.index_dir}")


if __name__ == "__main__":
    main()
