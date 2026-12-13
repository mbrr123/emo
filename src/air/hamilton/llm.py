"""Local LLM backends for HAMILTON explanations (Qwen3 via Ollama or llama.cpp server).

httpx is imported lazily so the ranker and the tests never need it. Both backends ask for JSON
constrained to ``REPLY_SCHEMA`` and turn Qwen3's thinking off (``/no_think`` in the prompt; Ollama's
``think: false`` as well).
"""

from __future__ import annotations

import json
from typing import Any, Protocol

REPLY_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "explanation": {"type": "string", "description": "Exactly two sentences."},
        "suggested_line": {"type": "string", "description": "One empathetic sentence the agent can say."},
    },
    "required": ["explanation", "suggested_line"],
    "additionalProperties": False,
}


class LLMBackend(Protocol):
    """A local LLM that returns a parsed JSON reply."""
    def complete(self, system: str, user: str, timeout_s: float) -> dict[str, Any]:
        """Return the parsed JSON reply. Raise on any error or timeout."""
        ...


def _strip_think(text: str) -> str:
    # Qwen3 may still emit an empty <think></think> block before the JSON.
    if "</think>" in text:
        text = text.split("</think>", 1)[1]
    return text.strip()


class OllamaBackend:
    """Ollama ``/api/chat`` with a JSON schema and ``/no_think``."""
    def __init__(self, model: str, base_url: str = "http://127.0.0.1:11434", max_tokens: int = 160,
                 temperature: float = 0.2) -> None:
        self.model, self.base_url = model, base_url.rstrip("/")
        self.max_tokens, self.temperature = max_tokens, temperature

    def complete(self, system: str, user: str, timeout_s: float) -> dict[str, Any]:
        import httpx

        r = httpx.post(
            f"{self.base_url}/api/chat",
            json={
                "model": self.model,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                "stream": False,
                "think": False,
                "format": REPLY_SCHEMA,
                "options": {"temperature": self.temperature, "num_predict": self.max_tokens},
            },
            timeout=timeout_s,
        )
        r.raise_for_status()
        return json.loads(_strip_think(r.json()["message"]["content"]))


class LlamaCppBackend:
    """llama.cpp ``llama-server`` OpenAI-compatible endpoint."""

    def __init__(self, model: str, base_url: str = "http://127.0.0.1:8080", max_tokens: int = 160,
                 temperature: float = 0.2) -> None:
        self.model, self.base_url = model, base_url.rstrip("/")
        self.max_tokens, self.temperature = max_tokens, temperature

    def complete(self, system: str, user: str, timeout_s: float) -> dict[str, Any]:
        import httpx

        r = httpx.post(
            f"{self.base_url}/v1/chat/completions",
            json={
                "model": self.model,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                "max_tokens": self.max_tokens,
                "temperature": self.temperature,
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "hamilton_explanation", "schema": REPLY_SCHEMA},
                },
            },
            timeout=timeout_s,
        )
        r.raise_for_status()
        return json.loads(_strip_think(r.json()["choices"][0]["message"]["content"]))


def make_backend(kind: str, model: str, base_url: str, max_tokens: int, temperature: float) -> LLMBackend | None:
    """Build the configured backend, or None to run on templates only."""
    if kind == "ollama":
        return OllamaBackend(model, base_url, max_tokens, temperature)
    if kind == "llamacpp":
        return LlamaCppBackend(model, base_url, max_tokens, temperature)
    return None
