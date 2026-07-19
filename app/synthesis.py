"""Answer synthesis: grounded LLM answer over retrieved chunks.

Backend chain:
  1. Claude (when ANTHROPIC_API_KEY is set)
  2. Local Ollama model (default: llama3.1) — keeps the demo fully offline
If both are unavailable the API still responds, returning the retrieved
sources with an explanatory message instead of a synthesized answer.
"""

from __future__ import annotations

import anthropic
import httpx

from app.config import settings
from app.retrieval import RetrievalResult

SYSTEM_PROMPT = (
    "You are a research paper assistant. Answer the question using ONLY the "
    "provided context passages. Cite sources inline as [source: filename]. "
    "If the context does not contain the answer, say so explicitly — do not "
    "guess or use outside knowledge."
)


def _format_context(results: list[RetrievalResult]) -> str:
    blocks = []
    for r in results:
        blocks.append(f"[source: {r.chunk.source}]\n{r.chunk.text}")
    return "\n\n---\n\n".join(blocks)


def _user_prompt(question: str, results: list[RetrievalResult]) -> str:
    return f"Context passages:\n\n{_format_context(results)}\n\nQuestion: {question}"


def _claude_answer(question: str, results: list[RetrievalResult]) -> str:
    client = anthropic.Anthropic(api_key=settings.anthropic_api_key)
    response = client.messages.create(
        model=settings.llm_model,
        max_tokens=settings.llm_max_tokens,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": _user_prompt(question, results)}],
    )
    return next((b.text for b in response.content if b.type == "text"), "")


def _ollama_answer(question: str, results: list[RetrievalResult]) -> str:
    response = httpx.post(
        f"{settings.ollama_base_url}/api/chat",
        json={
            "model": settings.ollama_model,
            "stream": False,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": _user_prompt(question, results)},
            ],
        },
        timeout=settings.ollama_timeout,
    )
    response.raise_for_status()
    return response.json()["message"]["content"]


def synthesize(question: str, results: list[RetrievalResult]) -> tuple[str, str]:
    """Return (answer, mode) where mode is 'claude', 'ollama', or 'unavailable'."""
    if not results:
        return "No relevant passages found in the corpus.", "unavailable"

    errors: list[str] = []

    if settings.anthropic_api_key:
        try:
            return _claude_answer(question, results), "claude"
        except anthropic.APIError as e:
            errors.append(f"claude: {e.__class__.__name__}")

    try:
        return _ollama_answer(question, results), "ollama"
    except (httpx.HTTPError, KeyError) as e:
        errors.append(f"ollama: {e.__class__.__name__}")

    detail = "; ".join(errors)
    return (
        f"No LLM backend available ({detail}). "
        f"Is Ollama running? Try: ollama serve && ollama pull {settings.ollama_model}. "
        "Retrieved sources are included in this response.",
        "unavailable",
    )
