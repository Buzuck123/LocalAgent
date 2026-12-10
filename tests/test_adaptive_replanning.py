import json
from agent import core


def test_planner_continue_decision_uses_two_requests(monkeypatch):
    responses = [
        {"decision": "continue", "reason": "Нужна дополнительная работа"},
        {"task_prompt": "Продолжи текущий этап с уточнением"},
    ]
    calls = []

    def fake_client_chat(messages, tools=None, reasoning=True, model=None):
        calls.append(messages)
        return {"message": {"content": json.dumps(responses.pop(0), ensure_ascii=False)}}

    monkeypatch.setattr(core, "_client_chat", fake_client_chat)
    decision = core._review_step(
        {"goal": "Задача", "steps": [{"id": "step_1", "status": "in_progress"}]},
        {"id": "step_1", "description": "Выполнить работу", "expected_result": "Результат готов"},
        "Частичный результат",
        [],
    )
    assert decision["decision"] == "continue_step"
    assert decision["task_prompt"] == "Продолжи текущий этап с уточнением"
    assert len(calls) == 2


def test_planner_revise_plan_uses_separate_followup(monkeypatch):
    responses = [
        {"decision": "revise_plan", "reason": "Текущий маршрут не подходит"},
        {"plan_update": {"steps": [
            {"id": "new_a", "description": "Исследовать альтернативу", "expected_result": "Подход выбран"},
            {"id": "new_b", "description": "Реализовать альтернативу", "expected_result": "Результат готов", "dependencies": ["new_a"]},
        ]}},
    ]
    calls = []

    def fake_client_chat(messages, tools=None, reasoning=True, model=None):
        calls.append(messages)
        return {"message": {"content": json.dumps(responses.pop(0), ensure_ascii=False)}}

    monkeypatch.setattr(core, "_client_chat", fake_client_chat)
    decision = core._review_step(
        {"goal": "Задача", "steps": [{"id": "step_1", "status": "in_progress"}]},
        {"id": "step_1", "description": "Первоначальный способ", "expected_result": "Результат получен"},
        "Первый подход не сработал",
        [],
    )
    assert decision["decision"] == "revise_plan"
    assert len(decision["plan_update"]["steps"]) == 2
    assert decision["plan_update"]["steps"][0]["id"] == "revised_step_1"\n    assert decision["plan_update"]["steps"][1]["id"] == "revised_step_2"\n    assert decision["plan_update"]["steps"][1]["dependencies"] == ["revised_step_1"]
    assert len(calls) == 2


def test_planner_first_phase_rejects_embedded_followup_payload(monkeypatch):
    response = {"decision": "continue", "reason": "Продолжить", "task_prompt": "Нельзя в первой фазе"}
    monkeypatch.setattr(core, "_client_chat", lambda *args, **kwargs: {
        "message": {"content": json.dumps(response, ensure_ascii=False)}
    })
    try:
        core._review_step(
            {"goal": "Задача", "steps": []},
            {"id": "step_1", "description": "Этап", "expected_result": "Результат"},
            "Отчёт исполнителя",
            [],
        )
    except ValueError as exc:
        assert "exactly decision and reason" in str(exc)
    else:
        raise AssertionError("First Planner phase must not include branch payload")


def test_revision_requires_a_meaningful_remaining_route():
    untouched = {"steps": [{"id": "step_1", "status": "in_progress"}, {"id": "step_2", "status": "pending"}]}
    try:
        core._validate_revision_size_for_plan(untouched, {
            "decision": "revise_plan", "plan_update": {"steps": ["Do one thing"]},
        })
    except ValueError as exc:
        assert "one-stage plan" in str(exc)
    else:
        raise AssertionError("A one-stage plan must not replace an untouched multi-stage route")
