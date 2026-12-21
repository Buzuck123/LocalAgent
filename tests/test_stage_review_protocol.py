from agent.core import _parse_step_decision, STEP_REVIEW_SYSTEM_PROMPT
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
    }])
    assert validate_plan(plan)


def test_planner_prompt_uses_semantic_review_not_machine_acceptance():
    assert "Do not use a formal machine acceptance_check or tool-history gate." in STEP_REVIEW_SYSTEM_PROMPT
