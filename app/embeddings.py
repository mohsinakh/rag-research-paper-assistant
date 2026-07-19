"""Dense embeddings via sentence-transformers (local, no API key needed)."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from sentence_transformers import SentenceTransformer

from app.config import settings


@lru_cache(maxsize=1)
def get_model() -> SentenceTransformer:
    return SentenceTransformer(settings.embedding_model)


def embed_texts(texts: list[str]) -> np.ndarray:
    return get_model().encode(
        texts, normalize_embeddings=True, show_progress_bar=False
    )


def embed_query(query: str) -> np.ndarray:
    return embed_texts([query])[0]
