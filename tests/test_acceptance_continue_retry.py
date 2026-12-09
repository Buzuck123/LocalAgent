import agent.core as core


def test_planner_continue_decision_requests_only_additional_instruction():
    decision = core._parse_step_decision(
        '{"decision":"continue","reason":"Требуется дополнительная работа",'
        '"task_prompt":"Продолжи этап и проверь результат."}'
    )
    assert decision["decision"] == "continue_step"
    assert decision["task_prompt"] == "Продолжи этап и проверь результат."


def test_planner_accept_decision_does_not_need_tool_evidence_or_verification():
    decision = core._parse_step_decision(
        '{"decision":"accept","reason":"Результат пригоден"}'
    )
    assert decision["decision"] == "complete_step"
    assert decision["verification"] is None
