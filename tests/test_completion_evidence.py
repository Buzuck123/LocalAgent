from agent.core import _tool_result_is_successful, _plan_steps_are_complete, _fallback_final_answer
from agent.planning import create_plan, validate_plan


def test_tool_result_error_is_not_evidence():
    assert _tool_result_is_successful({"error": "permission denied"}) is False
    assert _tool_result_is_successful({"ok": False, "error": "failed"}) is False
    assert _tool_result_is_successful({"exit_code": 2}) is False
    assert _tool_result_is_successful({"exit_code": 0, "timed_out": False}) is True


def test_new_plan_does_not_assign_a_completion_mode():
    plan = create_plan("Do work", [
        {"id": "step_1", "description": "Work", "expected_result": "Done"},
        {"id": "step_2", "description": "Answer", "expected_result": "Text", "completion_mode": "response"},
    ])
    assert validate_plan(plan)
    assert all("completion_mode" not in step for step in plan["steps"])


def test_new_plan_does_not_persist_legacy_acceptance_check():
    plan = create_plan("Create file", [{
        "id": "step_1", "description": "Create file", "expected_result": "File exists",
        "acceptance_check": {"type": "file_exists", "path": "out.txt"},
    }])
    assert "acceptance_check" not in plan["steps"][0]


def test_blocked_step_pauses_plan_until_user_clarification():
    from agent.planning import set_step_status, current_step

    plan = create_plan("Do work", [
        {"id": "step_1", "description": "Choose option", "expected_result": "Option selected"},
        {"id": "step_2", "description": "Continue work", "expected_result": "Work completed"},
    ])
    set_step_status(plan, "step_1", "blocked", reason="Нужен ответ пользователя.")
    assert plan["steps"][0]["status"] == "blocked"
    assert plan["current_step_id"] == "step_1"
    assert current_step(plan)["id"] == "step_1"
    assert plan["status"] == "paused"


def test_completed_plan_is_not_blocked_by_historical_tool_failures():
    plan = {
        "steps": [
            {"id": "step_1", "status": "completed"},
            {"id": "step_2", "status": "completed"},
            {"id": "step_3", "status": "completed"},
        ]
    }
    assert _plan_steps_are_complete(plan)


def test_incomplete_plan_does_not_suppress_tool_failure_blocker():
    plan = {
        "steps": [
            {"id": "step_1", "status": "completed"},
            {"id": "step_2", "status": "in_progress"},
        ]
    }
    assert not _plan_steps_are_complete(plan)


def test_fallback_final_answer_reports_verified_step_results():
    answer = _fallback_final_answer({
        "steps": [{
            "id": "step_1",
            "description": "Prepare audio segments",
            "status": "completed",
            "review_reason": "Created 6 segment files.",
        }]
    })
    assert "Prepare audio segments" in answer
    assert "Created 6 segment files." in answer
    assert "пустой ответ" in answer
