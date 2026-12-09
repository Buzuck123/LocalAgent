from agent.core import _completion_evidence_problem, _parse_step_decision, STEP_REVIEW_SYSTEM_PROMPT
from agent.planning import create_plan, validate_plan


def test_formal_acceptance_check_is_not_persisted_in_plan():
    plan = create_plan("Тест", [{
        "id": "step_1",
        "description": "Создать результат",
        "expected_result": "Результат готов",
        "acceptance_check": {"type": "file_exists", "path": "result.txt"},
    }])
    assert "acceptance_check" not in plan["steps"][0]
    assert validate_plan(plan)


def test_semantic_planner_decision_does_not_require_verification_field():
    decision = _parse_step_decision('{"decision":"accept","reason":"Результат пригоден"}')
    assert decision["decision"] == "complete_step"
    assert decision["reason"] == "Результат пригоден"
    assert decision["verification"] is None


def test_machine_criteria_and_tool_evidence_do_not_gate_acceptance():
    step = {"expected_result": "Результат готов"}
    assert _completion_evidence_problem(step, [], None) is None
    assert _completion_evidence_problem({
        "acceptance_check": {"type": "file_exists", "path": "missing.txt"}
    }, [], None) is None


def test_planner_prompt_uses_semantic_review_not_machine_acceptance():
    assert "Do not use a formal machine acceptance_check or tool-history gate." in STEP_REVIEW_SYSTEM_PROMPT
