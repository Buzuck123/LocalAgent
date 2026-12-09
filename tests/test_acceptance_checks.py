from agent.planning import create_plan, validate_plan, set_step_status


def test_machine_acceptance_fields_are_ignored_when_creating_plan():
    plan = create_plan("Создать файл", [{
        "id": "step_1",
        "description": "Создать файл",
        "expected_result": "Файл создан",
        "acceptance_check": {"type": "file_exists", "path": "result.txt"},
        "completion_mode": "tool",
    }])
    assert validate_plan(plan)
    assert "acceptance_check" not in plan["steps"][0]
    assert "completion_mode" not in plan["steps"][0]


def test_legacy_plan_without_acceptance_fields_remains_valid():
    plan = create_plan("Старая задача", [{
        "id": "step_1",
        "description": "Выполнить задачу",
        "expected_result": "Получен результат",
    }])
    assert validate_plan(plan)
    assert "acceptance_check" not in plan["steps"][0]


def test_unknown_legacy_acceptance_field_does_not_change_plan_schema():
    plan = create_plan("Задача", [{
        "id": "step_1",
        "description": "Этап",
        "expected_result": "Результат",
        "acceptance_check": {"type": "model_says_success"},
    }])
    assert validate_plan(plan)
    assert "acceptance_check" not in plan["steps"][0]


def test_stage_acceptance_receipt_is_controller_owned():
    plan = create_plan("Выполнить", [{
        "id": "step_1",
        "description": "Сделать работу",
        "expected_result": "Результат получен",
    }])
    set_step_status(plan, "step_1", "completed", verification="Planner accepted: result reviewed")
    assert plan["steps"][0]["status"] == "completed"
    assert plan["steps"][0]["verification"] == "Planner accepted: result reviewed"
