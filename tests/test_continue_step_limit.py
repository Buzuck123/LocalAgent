import json
from types import SimpleNamespace

import agent.core as core


def test_repeated_continue_step_requests_replan_then_pauses_if_reviewer_refuses(tmp_path, monkeypatch):
    database_path = tmp_path / "continue_limit.sqlite3"
    workspace = tmp_path / "workspace"
    workspace.mkdir()

    monkeypatch.setattr(core.db, "settings", SimpleNamespace(database_path=database_path))
    monkeypatch.setattr(
        core,
        "settings",
        SimpleNamespace(
            max_tool_rounds=20,
            auto_resume_tasks=False,
            workspace_path=workspace,
            ollama_context_fallback=65536,
        ),
    )
    core.db.init_db()
    conversation = core.db.create_conversation("Continue-step limit test")
    task = core.db.create_task(conversation["id"], "Подготовь короткий результат")

    plan_response = {"steps": [{
        "id": "step_1",
        "description": "Подготовить короткий результат",
        "expected_result": "Короткий результат подготовлен",
        "success_criteria": ["Есть текстовый результат"],
        "completion_mode": "response",
    }, {
        "id": "step_2",
        "description": "Сохранить результат и подготовить итог",
        "expected_result": "Итоговое сообщение подготовлено",
        "completion_mode": "response",
        "success_criteria": ["Есть итоговое сообщение"],
    }]}
    continue_response = {
        "decision": "continue",
        "reason": "Нужно продолжить работу",
    }
    continue_followup = {
        "task_prompt": "Попробуй ещё раз подготовить результат.",
    }

    class FakeClient:
        def __init__(self):
            self.review_calls = 0

        def chat(self, messages, tools=None):
            system = "\n".join(str(m.get("content", "")) for m in messages if isinstance(m, dict) and m.get("role") == "system")
            if core.PLAN_SYSTEM_PROMPT in system:
                return {"message": {"content": json.dumps(plan_response, ensure_ascii=False)}}
            if core.STEP_TASK_PROMPT_SYSTEM in system:
                return {"message": {"content": json.dumps({
                    "task_prompt": "Подготовь короткий результат текстом."
                }, ensure_ascii=False)}}
            # Follow-up calls retain the review system prompt, so identify the
            # branch-specific request before treating the call as a new review.
            if messages and "task_prompt: a concrete instruction" in str(messages[-1].get("content", "")):
                return {"message": {"content": json.dumps(continue_followup, ensure_ascii=False)}}
            if core.STEP_REVIEW_SYSTEM_PROMPT in system:
                self.review_calls += 1
                return {"message": {"content": json.dumps(continue_response, ensure_ascii=False)}}
            return {"message": {"role": "assistant", "content": "Продолжаю."}}

    fake = FakeClient()
    monkeypatch.setattr(core, "client", fake)
    from agent.sandbox_manager import sandbox_manager
    monkeypatch.setattr(
        sandbox_manager, "execute",
        lambda conversation_id, command, **kwargs: {
            "stdout": "", "stderr": "", "exit_code": 0, "timed_out": False,
        },
    )
    monkeypatch.setattr(
        core, "_git_task_checkpoint",
        lambda conversation_id, task_id, label, **kwargs: {
            "root": f"/host-workspace/work/{task_id}", "rollback": kwargs.get("rollback", False),
            "output": "test checkpoint",
        },
    )

    core.Agent()._run_task(task["id"], core.TaskControl())

    saved = core.db.get_task(task["id"])
    checkpoint = json.loads(saved["checkpoint_json"])
    assert saved["status"] == "paused", saved.get("result")
    assert "после лимита продолжений" in saved["result"]
    assert "Planner не смог выбрать допустимый альтернативный маршрут" in saved["result"]
    assert "Какой другой подход" in saved["result"]
    assert checkpoint["step_attempts"]["step_1"] == 4
    assert checkpoint["plan"]["steps"][0]["status"] == "blocked"
    assert checkpoint["clarification"]["resolved"] is False
    assert checkpoint["clarification"]["question"] == "Какой другой подход или дополнительное условие следует учесть?"
    assert fake.review_calls == 7
