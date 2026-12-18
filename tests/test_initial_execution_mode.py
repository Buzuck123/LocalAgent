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



def test_submit_persists_initial_mode_in_new_task_checkpoint(monkeypatch):
    from types import SimpleNamespace

    task = {"id": "task-initial-mode"}
    updates = []

    class FakeClient:
        def models(self):
            return {"selected_model": "test-model", "models": [{"name": "test-model"}]}

        def model_profile(self, model):
            return {"num_ctx": 4096, "runtime_context_limit": 4096}

    class FakeThread:
        def __init__(self, target, args, daemon):
            self.target = target
            self.args = args

        def start(self):
            pass

    monkeypatch.setattr(core.db, "get_conversation", lambda cid: {"id": cid})
    monkeypatch.setattr(core.db, "list_tasks", lambda cid: [])
    monkeypatch.setattr(core.db, "create_task", lambda *args, **kwargs: task)
    monkeypatch.setattr(core.db, "get_app_setting", lambda key, default=None: default)
    monkeypatch.setattr(core.db, "update_task", lambda task_id, **fields: updates.append(fields))
    monkeypatch.setattr(core, "client", FakeClient())
    monkeypatch.setattr(core, "active_llm_provider", "ollama")
    monkeypatch.setattr(
        core, "settings",
        SimpleNamespace(model="test-model", llama_cpp_context=4096, ollama_context_fallback=4096),
    )
    monkeypatch.setattr(core.threading, "Thread", FakeThread)

    submitted = core.Agent().submit(
        "conversation-1", "Do the task", initial_mode="planned"
    )

    assert submitted is task
    checkpoint = json.loads(updates[-1]["checkpoint_json"])
    assert checkpoint["initial_execution_mode"] == "planned"
    assert "execution_mode" not in checkpoint
