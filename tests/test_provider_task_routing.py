import json

import pytest

from agent import core, web


def test_provider_switch_is_blocked_by_queued_or_running_tasks(monkeypatch):
    monkeypatch.setattr(
        web.db,
        "list_all_tasks",
        lambda: [{"id": "live", "status": "running", "checkpoint_json": "{}"}],
    )
    with pytest.raises(web.HTTPException) as exc:
        web.select_llm_provider(web.ProviderSelect(provider="llama_cpp"))
    assert exc.value.status_code == 409


def test_provider_switch_pins_legacy_paused_tasks_before_switch(monkeypatch):
    tasks = [
        {"id": "paused-qwen", "status": "paused", "checkpoint_json": json.dumps({"model": "qwen3.5:9b"})},
        {"id": "interrupted-old", "status": "interrupted", "checkpoint_json": "{}"},
        {"id": "done", "status": "completed", "checkpoint_json": "{}"},
    ]
    updates = []
    switched = []
    monkeypatch.setattr(web.db, "list_all_tasks", lambda: tasks)
    monkeypatch.setattr(
        web.db,
        "update_task",
        lambda task_id, **kwargs: updates.append((task_id, kwargs)),
    )
    monkeypatch.setattr(core, "active_llm_provider", "ollama")
    monkeypatch.setattr(
        core,
        "switch_llm_provider",
        lambda provider: switched.append(provider) or {"provider": provider},
    )
    monkeypatch.setattr(web, "get_llm_provider", lambda: {"status": {"available": True}})

    result = web.select_llm_provider(web.ProviderSelect(provider="llama_cpp"))

    assert result["provider"] == "llama_cpp"
    assert switched == ["llama_cpp"]
    pinned = {task_id: json.loads(kwargs["checkpoint_json"]) for task_id, kwargs in updates}
    assert pinned["paused-qwen"]["provider"] == "ollama"
    assert pinned["paused-qwen"]["model"] == "qwen3.5:9b"
    assert pinned["interrupted-old"]["provider"] == "ollama"
    assert "done" not in pinned


def test_task_client_context_overrides_active_provider_client(monkeypatch):
    original = object()
    pinned = object()
    monkeypatch.setattr(core, "client", original)
    token = core._CURRENT_TASK_CLIENT.set(pinned)
    try:
        assert core._task_client() is pinned
    finally:
        core._CURRENT_TASK_CLIENT.reset(token)
    assert core._task_client() is original



def test_provider_switch_reconciles_orphaned_cancellation(monkeypatch):
    task = {
        "id": "orphaned-cancel",
        "conversation_id": "conversation",
        "status": "cancelling",
        "checkpoint_json": "{}",
    }
    updates = []
    switched = []
    monkeypatch.setattr(web.db, "list_all_tasks", lambda: [task])
    monkeypatch.setattr(web.db, "update_task", lambda task_id, **kwargs: updates.append((task_id, kwargs)))
    monkeypatch.setattr(web.agent, "threads", {})
    monkeypatch.setattr(
        web.sandbox_manager,
        "interrupt_operation",
        lambda conversation_id: {"state": "idle", "interrupted": False},
    )
    monkeypatch.setattr(core, "active_llm_provider", "ollama")
    monkeypatch.setattr(core, "switch_llm_provider", lambda provider: switched.append(provider) or {"provider": provider})
    monkeypatch.setattr(web, "get_llm_provider", lambda: {"status": {"available": True}})

    result = web.select_llm_provider(web.ProviderSelect(provider="llama_cpp"))

    assert result["provider"] == "llama_cpp"
    assert switched == ["llama_cpp"]
    assert updates[0][1]["status"] == "cancelled"
    assert task["status"] == "cancelled"


def test_provider_switch_does_not_reconcile_live_cancellation_worker(monkeypatch):
    class LiveWorker:
        def is_alive(self):
            return True

    task = {
        "id": "live-cancel",
        "conversation_id": "conversation",
        "status": "cancelling",
        "checkpoint_json": "{}",
    }
    monkeypatch.setattr(web.db, "list_all_tasks", lambda: [task])
    monkeypatch.setattr(web.agent, "threads", {"live-cancel": LiveWorker()})
    monkeypatch.setattr(
        web.sandbox_manager,
        "interrupt_operation",
        lambda conversation_id: pytest.fail("must not interrupt a live worker here"),
    )

    with pytest.raises(web.HTTPException) as exc:
        web.select_llm_provider(web.ProviderSelect(provider="llama_cpp"))

    assert exc.value.status_code == 409



def test_agent_model_settings_are_provider_scoped_and_list_available_models(monkeypatch):
    class FakeClient:
        def models(self):
            return {
                "selected_model": "qwen3.5:9b",
                "models": [{"name": "bonsai2.5-27b"}, {"name": "qwen3.5:9b"}],
            }

    monkeypatch.setattr(core, "client", FakeClient())
    monkeypatch.setattr(core, "active_llm_provider", "ollama")
    values = {
        "planner_model_ollama": "bonsai2.5-27b",
        "executor_model_ollama": "qwen3.5:9b",
    }
    monkeypatch.setattr(web.db, "get_app_setting", lambda key, default=None: values.get(key, default))

    result = web.get_agent_model_settings()

    assert result["provider"] == "ollama"
    assert result["planner_model"] == "bonsai2.5-27b"
    assert result["executor_model"] == "qwen3.5:9b"
    assert [item["name"] for item in result["models"]] == ["bonsai2.5-27b", "qwen3.5:9b"]


def test_update_agent_model_settings_validates_and_persists_both_roles(monkeypatch):
    class FakeClient:
        def models(self):
            return {"models": [{"name": "planner-v2"}, {"name": "executor-v3"}]}

    saved = []
    monkeypatch.setattr(core, "client", FakeClient())
    monkeypatch.setattr(core, "active_llm_provider", "llama_cpp")
    monkeypatch.setattr(web.db, "set_app_setting", lambda key, value: saved.append((key, value)))

    result = web.update_agent_model_settings(web.AgentModelsSelect(
        planner_model="planner-v2", executor_model="executor-v3"
    ))

    assert result == {
        "provider": "llama_cpp",
        "planner_model": "planner-v2",
        "executor_model": "executor-v3",
    }
    assert saved == [
        ("planner_model_llama_cpp", "planner-v2"),
        ("executor_model_llama_cpp", "executor-v3"),
    ]


def test_update_agent_model_settings_rejects_models_outside_active_provider(monkeypatch):
    import pytest

    class FakeClient:
        def models(self):
            return {"models": [{"name": "available-model"}]}

    monkeypatch.setattr(core, "client", FakeClient())
    monkeypatch.setattr(core, "active_llm_provider", "ollama")

    with pytest.raises(web.HTTPException) as exc:
        web.update_agent_model_settings(web.AgentModelsSelect(
            planner_model="missing-planner", executor_model="available-model"
        ))

    assert exc.value.status_code == 400



def test_new_task_pins_selected_planner_and_executor_models(monkeypatch):
    class FakeClient:
        def models(self):
            return {
                "selected_model": "direct-model",
                "models": [
                    {"name": "direct-model"},
                    {"name": "planner-model"},
                    {"name": "executor-model"},
                ],
            }

        def model_profile(self, model):
            return {"num_ctx": 32768, "runtime_context_limit": 32768, "num_predict": None}

    class FakeThread:
        def __init__(self, *args, **kwargs):
            pass

        def start(self):
            pass

    saved = {}
    values = {
        "selected_ollama_model": "direct-model",
        "planner_model_ollama": "planner-model",
        "executor_model_ollama": "executor-model",
    }
    monkeypatch.setattr(core, "active_llm_provider", "ollama")
    monkeypatch.setattr(core, "client", FakeClient())
    monkeypatch.setattr(core.db, "get_conversation", lambda cid: {"id": cid})
    monkeypatch.setattr(core.db, "list_tasks", lambda cid: [])
    monkeypatch.setattr(core.db, "create_task", lambda *args, **kwargs: {"id": "new-task"})
    monkeypatch.setattr(core.db, "get_app_setting", lambda key, default=None: values.get(key, default))
    monkeypatch.setattr(core.db, "update_task", lambda task_id, **kwargs: saved.update(kwargs))
    monkeypatch.setattr(core.threading, "Thread", FakeThread)

    result = core.Agent().submit("conversation", "Сделай многоэтапный проект")

    checkpoint = json.loads(saved["checkpoint_json"])
    assert result["id"] == "new-task"
    assert checkpoint["model"] == "direct-model"
    assert checkpoint["planner_model"] == "planner-model"
    assert checkpoint["executor_model"] == "executor-model"
