import agent.core as core


def test_planner_continue_decision_is_not_overridden_by_machine_check():
    decision = core._parse_step_decision({
        "decision": "continue",
        "reason": "Требуется дополнительная работа",
        "task_prompt": "Продолжи этап и проверь результат.",
    }.__str__())
    assert decision["decision"] == "continue_step"
    assert decision["task_prompt"] == "Продолжи этап и проверь результат."


def test_executor_tool_history_is_not_an_acceptance_gate():
    step = {"acceptance_check": {"type": "file_exists", "path": "not-created.txt"}}
    assert core._completion_evidence_problem(step, [], None) is None
