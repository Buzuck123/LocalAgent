"""Shared pytest fixtures for deterministic provider selection."""
import pytest

from dataclasses import replace
from agent import core, db


@pytest.fixture(autouse=True)
def use_ollama_as_default_test_provider(monkeypatch):
    """Prevent the developer's persisted provider setting from leaking into tests.

    Tests that exercise llama.cpp or provider switching can explicitly replace
    these attributes; ordinary tests and FakeClient-based tests get a matching
    Ollama provider/client pair by default.
    """
    monkeypatch.setattr(core, "active_llm_provider", "ollama")
    monkeypatch.setattr(core, "client", core.OllamaClient())


@pytest.fixture(autouse=True)
def isolated_test_database(monkeypatch, tmp_path):
    """Give every test a fully initialized, isolated SQLite database."""
    test_settings = replace(db.settings, database_path=tmp_path / "agent.sqlite3")
    monkeypatch.setattr(db, "settings", test_settings)
    db.init_db()
