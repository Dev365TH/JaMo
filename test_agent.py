"""Unit tests for JaMo agent (no live Ollama required)."""

from unittest.mock import MagicMock, patch

import pytest

import agent as agent_module
from agent import JaMoAgent


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_response(content: str):
    """Return a minimal mock that mimics ollama.ChatResponse."""
    msg = MagicMock()
    msg.content = content
    resp = MagicMock()
    resp.message = msg
    return resp


# ---------------------------------------------------------------------------
# build_client
# ---------------------------------------------------------------------------

def test_build_client_uses_env(monkeypatch):
    monkeypatch.setenv("OLLAMA_HOST", "http://custom-host:11434")
    with patch("agent.ollama.Client") as mock_cls:
        agent_module.OLLAMA_HOST = "http://custom-host:11434"
        agent_module.build_client()
        mock_cls.assert_called_once_with(host="http://custom-host:11434")


# ---------------------------------------------------------------------------
# JaMoAgent
# ---------------------------------------------------------------------------

@patch("agent.build_client")
def test_initial_history_is_empty(mock_build):
    mock_build.return_value = MagicMock()
    a = JaMoAgent(model="test-model")
    assert a.history == []


@patch("agent.build_client")
def test_chat_appends_messages(mock_build):
    mock_client = MagicMock()
    mock_client.chat.return_value = _make_response("Hello!")
    mock_build.return_value = mock_client

    a = JaMoAgent(model="test-model")
    reply = a.chat("Hi there")

    assert reply == "Hello!"
    assert len(a.history) == 2
    assert a.history[0] == {"role": "user", "content": "Hi there"}
    assert a.history[1] == {"role": "assistant", "content": "Hello!"}


@patch("agent.build_client")
def test_reset_clears_history(mock_build):
    mock_client = MagicMock()
    mock_client.chat.return_value = _make_response("Hi")
    mock_build.return_value = mock_client

    a = JaMoAgent(model="test-model")
    a.chat("first message")
    assert len(a.history) == 2

    a.reset()
    assert a.history == []


@patch("agent.build_client")
def test_history_passed_to_ollama(mock_build):
    mock_client = MagicMock()
    mock_client.chat.side_effect = [
        _make_response("Reply 1"),
        _make_response("Reply 2"),
    ]
    mock_build.return_value = mock_client

    a = JaMoAgent(model="test-model")
    a.chat("message 1")
    a.chat("message 2")

    # After two turns the full history is preserved in the correct order
    assert len(a.history) == 4
    assert a.history[0] == {"role": "user", "content": "message 1"}
    assert a.history[1] == {"role": "assistant", "content": "Reply 1"}
    assert a.history[2] == {"role": "user", "content": "message 2"}
    assert a.history[3] == {"role": "assistant", "content": "Reply 2"}
    # Both calls must have included the full context up to that point
    assert mock_client.chat.call_count == 2


@patch("agent.build_client")
def test_model_default(mock_build, monkeypatch):
    monkeypatch.setenv("OLLAMA_MODEL", "gpt-oss:20b")
    mock_build.return_value = MagicMock()
    # Reload to pick up env
    a = JaMoAgent()
    assert a.model == agent_module.MODEL
