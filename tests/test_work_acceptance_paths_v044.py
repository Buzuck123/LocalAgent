from agent.planning import create_plan, validate_plan


def test_legacy_work_path_check_is_not_part_of_current_plan_schema():
    plan = create_plan("Создать файл в рабочей директории", [{
        "id": "step_1",
        "description": "Создать файл",
        "expected_result": "Файл создан",
        "acceptance_check": {"type": "file_exists", "path": "/work/result.csv"},
    }])
    assert validate_plan(plan)
    assert "acceptance_check" not in plan["steps"][0]


def test_legacy_python_acceptance_receipt_is_not_a_stage_gate():
    plan = create_plan("Запустить скрипт", [{
        "id": "step_1",
        "description": "Запустить скрипт",
        "expected_result": "Скрипт выполнил задачу",
        "acceptance_check": {"type": "python_tests_passed", "path": "/work/script.py"},
    }])
    assert validate_plan(plan)
    assert "acceptance_check" not in plan["steps"][0]
