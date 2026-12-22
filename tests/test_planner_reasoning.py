import json
from types import SimpleNamespace

import agent.core as core


def _valid_plan():
    return {
        "steps": [
            {"id": "step_1", "description": "First", "expected_result": "First done"},
            {"id": "step_2", "description": "Second", "expected_result": "Second done"},
        ]
    }


def test_plan_generation_keeps_planner_reasoning_enabled(monkeypatch):
    calls = []

    def fake_chat(messages, tools=None, **kwargs):
        calls.append(kwargs)
        return {"message": {"content": json.dumps(_valid_plan())}, "finish_reason": "stop"}

    monkeypatch.setattr(core, "_client_chat", fake_chat)
    monkeypatch.setattr(core, "_task_client", lambda: SimpleNamespace(last_generation_stats={}))

    plan = core._create_plan_with_retries("Complete a two-stage task", model="planner-model")

    assert len(plan["steps"]) == 2
    assert len(calls) == 1
    assert calls[0].get("reasoning") is True


def test_stage_review_keeps_planner_reasoning_enabled(monkeypatch):
    calls = []

    def fake_chat(messages, tools=None, **kwargs):
        calls.append(kwargs)
        return {
            "message": {
                "content": json.dumps(
                    {"decision": "accept", "reason": "The reported result matches the stage"}
                )
            },
            "finish_reason": "stop",
        }

    monkeypatch.setattr(core, "_client_chat", fake_chat)
    monkeypatch.setattr(core, "_task_client", lambda: SimpleNamespace(last_generation_stats={}))

    decision = core._review_step(
        {
            "goal": "Complete the project",
            "steps": [
                {
                    "id": "step_1",
                    "description": "Implement the first part",
                    "expected_result": "The first part works",
                    "status": "in_progress",
                }
            ],
        },
        {
            "id": "step_1",
            "description": "Implement the first part",
            "expected_result": "The first part works",
        },
        "Executor completed the first part.",
    )

    assert decision["decision"] == "complete_step"
    assert len(calls) == 1
    assert calls[0].get("reasoning") is True


def test_planner_retries_empty_length_response_once_without_reasoning(monkeypatch):
    calls = []
    responses = iter([
        {
            "message": {"content": "", "thinking": "I need to produce the decision JSON"},
            "finish_reason": "length",
            "model": "planner-model",
        },
        {
            "message": {"content": json.dumps({"decision": "accept", "reason": "Stage complete"})},
            "finish_reason": "stop",
            "model": "planner-model",
        },
    ])
    client = SimpleNamespace(last_generation_stats={"finish_reason": "length", "request_id": "req-1"})

    def fake_chat(messages, tools=None, **kwargs):
        calls.append(kwargs)
        return next(responses)

    monkeypatch.setattr(core, "_client_chat", fake_chat)
    monkeypatch.setattr(core, "_task_client", lambda: client)

    result = core._planner_chat_with_reasoning_fallback(
        [{"role": "user", "content": "Review this stage"}],
        reasoning=True,
        model="planner-model",
    )

    assert result["finish_reason"] == "stop"
    assert len(calls) == 2
    assert calls[0]["reasoning"] is True
    assert calls[1]["reasoning"] is False
    assert calls[1]["parent_request_id"] == "req-1"


def test_planner_does_not_retry_length_response_that_has_content_or_tool_calls(monkeypatch):
    for message in (
        {"content": "Partial but usable answer", "thinking": ""},
        {"content": "", "tool_calls": [{"id": "call-1"}]},
    ):
        calls = []
        response = {"message": message, "finish_reason": "length"}

        def fake_chat(messages, tools=None, **kwargs):
            calls.append(kwargs)
            return response

        monkeypatch.setattr(core, "_client_chat", fake_chat)
        monkeypatch.setattr(
            core, "_task_client",
            lambda: SimpleNamespace(last_generation_stats={"finish_reason": "length"}),
        )

        result = core._planner_chat_with_reasoning_fallback(
            [{"role": "user", "content": "Review this stage"}],
            tools=[{"type": "function"}],
            reasoning=True,
            model="planner-model",
        )

        assert result is response
        assert len(calls) == 1
        assert calls[0]["reasoning"] is True


def test_project_knowledge_planner_calls_keep_reasoning_enabled(monkeypatch, tmp_path):
    calls = []
    saved_handoffs = []
    applied_updates = []

    monkeypatch.setattr(core.db, "get_task", lambda _task_id: {"project_id": "project-1"})
    monkeypatch.setattr(core, "_task_knowledge_host_root", lambda _task_id: str(tmp_path))
    monkeypatch.setattr(core.project_knowledge, "read_current", lambda _root: {
        "architecture.md": "Existing architecture",
        "contracts.md": "",
        "decisions.md": "",
    })
    monkeypatch.setattr(
        core.project_knowledge,
        "save_handoff",
        lambda *args: saved_handoffs.append(args),
    )
    monkeypatch.setattr(
        core.project_knowledge,
        "apply_document_updates",
        lambda _root, updates: applied_updates.append(updates),
    )

    responses = iter([
        "Accepted-stage handoff.",
        '<knowledge file="architecture.md">Updated architecture</knowledge>',
    ])

    def fake_chat(messages, tools=None, **kwargs):
        calls.append(kwargs)
        return {"message": {"content": next(responses)}, "finish_reason": "stop"}

    monkeypatch.setattr(core, "_client_chat", fake_chat)
    monkeypatch.setattr(core, "_task_client", lambda: SimpleNamespace(last_generation_stats={}))

    result = core._update_project_knowledge_after_stage(
        "task-1",
        {"id": "step_1", "description": "Implement the first part"},
        "Executor report",
        {"goal": "Complete the project"},
        planner_model="planner-model",
    )

    assert result["handoff_saved"] is True
    assert len(saved_handoffs) == 1
    assert applied_updates == [{"architecture.md": "Updated architecture"}]
    assert len(calls) == 2
    assert all(call.get("reasoning") is True for call in calls)
