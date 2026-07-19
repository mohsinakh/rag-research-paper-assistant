from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=PROJECT_ROOT / ".env", extra="ignore")

    data_dir: Path = PROJECT_ROOT / "data" / "papers"
    index_dir: Path = PROJECT_ROOT / "index"

    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    chunk_size: int = 800
    chunk_overlap: int = 120

    top_k: int = 5
    # Weight of dense (FAISS) scores in hybrid fusion; BM25 gets 1 - dense_weight.
    dense_weight: float = 0.5
    # Reciprocal Rank Fusion constant.
    rrf_k: int = 60

    anthropic_api_key: str = ""
    llm_model: str = "claude-opus-4-8"
    llm_max_tokens: int = 1024

    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.1"
    ollama_timeout: float = 120.0


settings = Settings()
