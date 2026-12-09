import agent.core as core
from agent.planning import create_plan


def test_formal_check_is_ignored_when_creating_a_stage():
    plan = create_plan("Сделать работу", [{
        "id": "stage",
        "description": "Создать результат",
        "expected_result": "Результат готов",
        "acceptance_check": {"type": "file_exists", "path": "missing.txt"},
    }])
    assert "acceptance_check" not in plan["steps"][0]


def test_resume_rechecks_completed_stage_with_planner(monkeypatch):
    plan = create_plan("Задача", [
        {"id": "stage_1", "description": "Первый этап", "expected_result": "Первый результат"},
        {"id": "stage_2", "description": "Второй этап", "expected_result": "Второй результат"},
    ])
    plan["steps"][0]["status"] = "completed"
    plan["steps"][0]["verification"] = "Сохранённый результат"
    plan["steps"][1]["status"] = "in_progress"
    attempts = {"stage_1": 1, "stage_2": 2}
    calls = []

    monkeypatch.setattr(core, "_review_step", lambda *args, **kwargs: calls.append(args) or {
        "decision": "continue_step",
        "reason": "Сохранённый результат требует уточнения",
        "task_prompt": "Уточни первый этап",
    })

    affected = core._review_completed_steps_on_resume(
        plan, [], attempts, {}, "task-id",
        conversation_id="conversation-id",
    )

    assert calls
    assert affected == {"stage_1", "stage_2"}
    assert plan["steps"][0]["status"] == "in_progress"
    assert plan["steps"][0]["task_prompt"] == "Уточни первый этап"
    assert plan["steps"][1]["status"] == "pending"
    assert attempts == {}
