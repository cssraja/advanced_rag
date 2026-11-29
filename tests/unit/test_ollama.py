from __future__ import annotations

from unittest.mock import Mock

import pytest

from advanced_rag.generation.ollama import OllamaChatModel


def test_ollama_chat_model_sends_messages_and_returns_assistant_content(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    response = Mock()
    response.json.return_value = {
        "message": {"role": "assistant", "content": "Answer [S1]"}
    }
    post = Mock(return_value=response)
    monkeypatch.setattr("advanced_rag.generation.ollama.requests.post", post)
    messages = [
        {"role": "system", "content": "Ground your answer."},
        {"role": "user", "content": "Question and source."},
    ]

    answer = OllamaChatModel(model_name="llama3.2:3b").generate(messages)

    assert answer == "Answer [S1]"
    post.assert_called_once_with(
        "http://localhost:11434/api/chat",
        json={
            "model": "llama3.2:3b",
            "messages": messages,
            "stream": False,
        },
        timeout=120,
    )
    response.raise_for_status.assert_called_once_with()


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ([], "invalid chat response"),
        ({}, "missing its assistant message"),
        ({"message": {"content": ""}}, "missing assistant content"),
    ],
)
def test_ollama_chat_model_rejects_malformed_responses(
    monkeypatch: pytest.MonkeyPatch,
    payload: object,
    message: str,
) -> None:
    response = Mock()
    response.json.return_value = payload
    monkeypatch.setattr(
        "advanced_rag.generation.ollama.requests.post",
        Mock(return_value=response),
    )

    with pytest.raises(RuntimeError, match=message):
        OllamaChatModel().generate([{"role": "user", "content": "Question."}])
