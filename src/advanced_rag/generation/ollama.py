"""Ollama chat-model client for grounded answer generation."""

from __future__ import annotations

from collections.abc import Sequence

import requests

from advanced_rag.generation.prompts import RAGPromptMessage


class OllamaChatModel:
    """Send chat messages to a locally running Ollama server."""

    def __init__(
        self,
        *,
        model_name: str = "llama3.2:3b",
        base_url: str = "http://localhost:11434",
        timeout_seconds: float = 120,
    ) -> None:
        if not model_name.strip():
            raise ValueError("model_name cannot be empty.")
        if not base_url.strip():
            raise ValueError("base_url cannot be empty.")
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be greater than zero.")

        self._model_name = model_name
        self._chat_url = f"{base_url.rstrip('/')}/api/chat"
        self._timeout_seconds = timeout_seconds

    def generate(self, messages: Sequence[RAGPromptMessage]) -> str:
        """Return the assistant response for the supplied chat messages."""
        response = requests.post(
            self._chat_url,
            json={
                "model": self._model_name,
                "messages": list(messages),
                "stream": False,
            },
            timeout=self._timeout_seconds,
        )
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, dict):
            raise RuntimeError("Ollama returned an invalid chat response.")

        message = payload.get("message")
        if not isinstance(message, dict):
            raise RuntimeError("Ollama response is missing its assistant message.")
        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            raise RuntimeError("Ollama response is missing assistant content.")
        return content.strip()
