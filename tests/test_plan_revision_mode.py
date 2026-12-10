import json
from agent.core import _parse_step_decision, _controller_revise_plan_specs, _restore_revised_plan_terminal_states
from agent.planning import create_plan


def test_plan_revision_accepts_compact_string_steps():
    parsed = _parse_step_decision(json.dumps({
        "decision": "revise_plan", "reason": "Нужно изменить оставшийся маршрут",
        "plan_update": {"steps": ["Сначала изучить существующую структуру", "Затем реализовать недостающую часть"]},
    }, ensure_ascii=False))
    steps = parsed["plan_update"]["steps"]
    assert len(steps) == 2
    assert steps[0]["description"] == "Сначала изучить существующую структуру"
    assert "completion_mode" not in steps[0]
    assert steps[1]["id"] == "revised_step_2"


def test_revised_steps_drop_old_plan_metadata():
    parsed = _parse_step_decision(json.dumps({
        "decision": "revise_plan", "reason": "Нужен альтернативный подход",
        "plan_update": {"steps": [{
            "id": "step_2", "description": "Подготовить альтернативный текстовый результат",
            "expected_result": "Получен результат", "success_criteria": ["Есть вывод"],
            "completion_mode": "response", "status": "completed", "verification": "untrusted model claim",
            "dependencies": ["step_1"],
        }]},
    }, ensure_ascii=False))
    step = parsed["plan_update"]["steps"][0]
    assert step["id"] == "revised_step_1"
    assert step["expected_result"] == "Получен результат"
    assert step["dependencies"] == ["step_1"]
    assert "completion_mode" not in step
    assert "status" not in step
    assert "verification" not in step
    assert "success_criteria" not in step


def test_blocked_decision_requires_a_user_question():
    parsed = _parse_step_decision(json.dumps({
        "decision": "blocked", "reason": "Без данных пользователя продолжать нельзя",
        "question": "Какой вариант выбрать?",
    }, ensure_ascii=False))
    assert parsed["decision"] == "question"
    assert parsed["question"] == "Какой вариант выбрать?"


def test_controller_keeps_completed_stages_and_only_new_remaining_stages():
    previous = [{
        "id": "step_1", "description": "Already done", "expected_result": "Done",
        "status": "completed", "review_reason": "Observed output",
    }]
    remaining = [
        {"id": "revised_step_1", "description": "New first stage", "expected_result": "First result", "dependencies": ["step_1"]},
        {"id": "revised_step_2", "description": "New second stage", "expected_result": "Second result", "dependencies": ["revised_step_1"], "status": "completed", "review_reason": "Model claim"},
    ]
    specs = _controller_revise_plan_specs(previous, remaining, revision_number=3)
    assert [step["id"] for step in specs] == ["step_1", "adaptive_3_step_1", "adaptive_3_step_2"]
    assert specs[1]["dependencies"] == ["step_1"]
    assert "status" not in specs[2]
    assert "review_reason" not in specs[2]
    plan = create_plan("Goal", specs)
    next_step = _restore_revised_plan_terminal_states(plan, previous)
    assert plan["steps"][0]["status"] == "completed"
    assert plan["steps"][0]["review_reason"] == "Observed output"
    assert next_step["id"] == "adaptive_3_step_1"


def test_revision_cannot_replace_untouched_multi_stage_plan_with_one_stage():
    from agent.core import _validate_revision_size_for_plan
    untouched = {"steps": [{"id": "step_1", "status": "in_progress"}, {"id": "step_2", "status": "pending"}]}
    try:
        _validate_revision_size_for_plan(untouched, {"decision": "revise_plan", "plan_update": {"steps": ["Do one thing"]}})
    except ValueError as exc:
        assert "one-stage plan" in str(exc)
    else:
        raise AssertionError("A one-stage revised plan must not replace an untouched multi-stage route")
