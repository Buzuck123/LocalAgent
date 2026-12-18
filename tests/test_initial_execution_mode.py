import json

import pytest

from agent import core


@pytest.mark.parametrize(
    ("requested_mode", "expected_mode"),
    [("planned", "planned"), ("simple", "simple")],
)
def test_explicit_initial_mode_skips_automatic_router(monkeypatch, requested_mode, expected_mode):
    monkeypatch.setattr(core, "_is_production_provider_client", lambda client: pytest.fail("router check must be skipped"))
    monkeypatch.setattr(core, "select_execution_mode_with_llm", lambda *args, **kwargs: pytest.fail("LLM router must be skipped"))
    monkeypatch.setattr(core, "classify_execution_mode", lambda *args, **kwargs: pytest.fail("classifier must be skipped"))

    assert core._resolve_initial_execution_mode(
        requested_mode, "user request", reasoning=False
    ) == expected_mode


def test_auto_initial_mode_uses_llm_router_for_production_provider(monkeypatch):
    monkeypatch.setattr(core, "_task_client", lambda: object())
    monkeypatch.setattr(core, "_is_production_provider_client", lambda client: True)
    calls = []
    monkeypatch.setattr(
        core,
        "select_execution_mode_with_llm",
        lambda message, attachments, reasoning=True: calls.append((message, attachments, reasoning)) or "planned",
    )
    monkeypatch.setattr(
        core, "classify_execution_mode",
        lambda *args, **kwargs: pytest.fail("deterministic classifier must not replace production router"),
    )

    assert core._resolve_initial_execution_mode(
        "auto", "compare alternatives", [{"name": "input.csv"}], reasoning=False
    ) == "planned"
    assert calls == [("compare alternatives", [{"name": "input.csv"}], False)]


def test_auto_initial_mode_keeps_deterministic_fallback_for_injected_clients(monkeypatch):
    monkeypatch.setattr(core, "_task_client", lambda: object())
    monkeypatch.setattr(core, "_is_production_provider_client", lambda client: False)
    monkeypatch.setattr(
        core, "select_execution_mode_with_llm",
        lambda *args, **kwargs: pytest.fail("LLM router must not be used for injected clients"),
    )
    calls = []
    monkeypatch.setattr(
        core,
        "classify_execution_mode",
        lambda message, attachments: calls.append((message, attachments)) or "simple",
    )

    assert core._resolve_initial_execution_mode("auto", "small task") == "simple"
    assert calls == [("small task", [])]


@pytest.mark.parametrize("invalid_mode", ["", "automatic", "direct", "PLAN", "unknown"])
def test_invalid_initial_mode_is_rejected(invalid_mode):
    with pytest.raises(ValueError, match="initial_mode"):
        core._resolve_initial_execution_mode(invalid_mode, "task")
