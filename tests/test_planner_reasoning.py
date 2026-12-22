import json

import agent.core as core


def test_plan_generation_disables_planner_reasoning(monkeypatch):
    calls = []

    def fake_chat(messages, tools=None, **kwargs):
        calls.append(kwargs)
        return {
            "message": {
                "content": json.dumps(
                    {
                        "steps": [
                            {"id": "step_1", "description": "First", "expected_result": "First done"},
                            {"id": "step_2", "description": "Second", "expected_result": "Second done"},
                        ]
                    }
                )
            }
        }

    monkeypatch.setattr(core, "_client_chat", fake_chat)

    plan = core._create_plan_with_retries("Complete a two-stage task", model="planner-model")

    assert len(plan["steps"]) == 2
    assert calls
    assert all(call.get("reasoning") is False for call in calls)


def test_stage_review_disables_planner_reasoning(monkeypatch):
    calls = []

    def fake_chat(messages, tools=None, **kwargs):
        calls.append(kwargs)
        return {
            "message": {
                "content": json.dumps(
                    {"decision": "accept", "reason": "The reported result matches the stage"}
                )
            }
        }

    monkeypatch.setattr(core, "_client_chat", fake_chat)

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
    assert calls
    assert all(call.get("reasoning") is False for call in calls)


def test_project_knowledge_planner_calls_disable_reasoning(monkeypatch, tmp_path):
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
        return {"message": {"content": next(responses)}}

    monkeypatch.setattr(core, "_client_chat", fake_chat)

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
    assert all(call.get("reasoning") is False for call in calls)
