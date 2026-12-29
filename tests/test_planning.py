import pytest

from agent.planning import create_plan, validate_plan, current_step, set_step_status, pause_plan


def make_plan():
    return create_plan("Подготовить отчёт", [
        {"id": "step_1", "description": "Собрать данные", "expected_result": "Получен набор исходных данных"},
        {"id": "step_2", "description": "Подготовить отчёт", "expected_result": "Отчёт сохранён и проверен"},
    ])


def test_new_plan_starts_with_first_step():
    plan = make_plan()
    assert validate_plan(plan)
    assert plan["status"] == "in_progress"
    assert current_step(plan)["id"] == "step_1"
    assert plan["steps"][0]["status"] == "in_progress"
    assert plan["steps"][1]["status"] == "pending"
    assert "success_criteria" not in plan["steps"][0]
    assert "verification" not in plan["steps"][0]


def test_planner_acceptance_advances_without_machine_verification_field():
    plan = make_plan()
    set_step_status(plan, "step_1", "completed", reason="Полезный результат принят")
    assert plan["steps"][0]["status"] == "completed"
    assert plan["steps"][0]["review_reason"] == "Полезный результат принят"
    assert current_step(plan)["id"] == "step_2"
    assert plan["steps"][1]["status"] == "in_progress"


def test_plan_completes_when_all_stages_are_completed():
    plan = make_plan()
    set_step_status(plan, "step_1", "completed", reason="Первый этап принят")
    set_step_status(plan, "step_2", "completed", reason="Второй этап принят")
    assert plan["status"] == "completed"
    assert plan["current_step_id"] is None
    assert current_step(plan) is None


def test_blocked_stage_pauses_plan():
    plan = make_plan()
    set_step_status(plan, "step_1", "blocked", reason="Нужно уточнение пользователя")
    assert plan["status"] == "paused"
    assert current_step(plan)["status"] == "blocked"


def test_pause_preserves_incomplete_steps():
    plan = pause_plan(make_plan())
    assert plan["status"] == "paused"
    assert current_step(plan)["id"] == "step_1"


def test_duplicate_step_ids_are_rejected():
    with pytest.raises(ValueError, match="Повторяющийся id"):
        create_plan("Тест", [
            {"id": "same", "description": "Первый этап", "expected_result": "Результат 1"},
            {"id": "same", "description": "Второй этап", "expected_result": "Результат 2"},
        ])
