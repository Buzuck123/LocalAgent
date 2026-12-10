from agent.core import _parse_step_decision, STEP_REVIEW_SYSTEM_PROMPT, _review_completed_steps_on_resume
from agent.planning import create_plan, validate_plan


def test_planner_decision_reason_is_the_only_review_receipt():
    decision = _parse_step_decision('{"decision":"accept","reason":"Результат пригоден"}')
    assert decision["decision"] == "complete_step"
    assert decision["reason"] == "Результат пригоден"
    assert "verification" not in decision


def test_planner_protocol_rejects_old_action_names():
    for action in ("complete_step", "continue_step", "revise_step", "question"):
        try:
            _parse_step_decision('{"decision":' + repr(action) + ',"reason":"old protocol"}')
        except ValueError:
            pass
        else:
            raise AssertionError(f"Old action {action} must be rejected")


def test_plan_has_no_machine_acceptance_fields_or_criteria():
    plan = create_plan("Тест", [{
        "id": "step_1", "description": "Создать результат", "expected_result": "Результат готов",
        "acceptance_check": {"type": "file_exists", "path": "result.txt"},
        "completion_mode": "tool", "success_criteria": ["Файл существует"],
    }])
    assert validate_plan(plan)
    assert "acceptance_check" not in plan["steps"][0]
    assert "completion_mode" not in plan["steps"][0]
    assert "success_criteria" not in plan["steps"][0]


def test_planner_prompt_uses_semantic_review_not_machine_acceptance():
    assert "Do not use a formal machine acceptance_check or tool-history gate." in STEP_REVIEW_SYSTEM_PROMPT


def test_resume_reviews_every_completed_stage_and_can_reopen_it(monkeypatch):
    plan = create_plan("Задача", [
        {"id": "stage_1", "description": "Первый этап", "expected_result": "Первый результат"},
        {"id": "stage_2", "description": "Второй этап", "expected_result": "Второй результат"},
    ])
    plan["steps"][0]["status"] = "completed"
    plan["steps"][0]["review_reason"] = "Сохранённый результат"
    plan["steps"][1]["status"] = "in_progress"
    attempts = {"stage_1": 1, "stage_2": 2}
    calls = []
    monkeypatch.setattr("agent.core._review_step", lambda *args, **kwargs: calls.append(args) or {
        "decision": "continue_step", "reason": "Сохранённый результат требует уточнения",
        "task_prompt": "Уточни первый этап",
    })
    affected = _review_completed_steps_on_resume(plan, [], attempts, {}, "task-id", conversation_id="conversation-id")
    assert calls
    assert affected == {"stage_1", "stage_2"}
    assert plan["steps"][0]["status"] == "in_progress"
    assert plan["steps"][0]["task_prompt"] == "Уточни первый этап"
    assert plan["steps"][1]["status"] == "pending"
    assert attempts == {}
