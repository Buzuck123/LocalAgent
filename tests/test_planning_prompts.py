import json
import agent.core as core
from agent.planning import create_plan, validate_plan


def test_plan_stores_only_stage_description_result_and_executor_handoff():
    plan = create_plan("Подготовить отчёт", [{
        "id": "step_1", "description": "Изучить данные", "expected_result": "Подготовлено резюме данных",
        "task_prompt": "Изучи предоставленные данные и подготовь резюме", "dependencies": [],
    }])
    step = plan["steps"][0]
    assert step["task_prompt"] == "Изучи предоставленные данные и подготовь резюме"
    assert step["dependencies"] == []
    assert validate_plan(plan)


def test_plan_requires_expected_result_and_dependencies_must_reference_prior_steps():
    try:
        create_plan("Тест", [{"description": "Этап", "expected_result": "Готово", "dependencies": ["unknown"]}])
    except ValueError as exc:
        assert "зависимости должны ссылаться" in str(exc)
    else:
        raise AssertionError("Unknown dependency must fail")


def test_planner_retries_after_invalid_plan(monkeypatch):
    responses = [
        {"message": {"content": json.dumps({"steps": [{"id": "step_1", "description": "Без ожидаемого результата"}]})}},
        {"message": {"content": json.dumps({"steps": [
            {"id": "step_1", "description": "Изучить исходные требования", "expected_result": "Требования зафиксированы"},
            {"id": "step_2", "description": "Подготовить план работ", "expected_result": "План содержит конкретные этапы"},
        ]})}},
    ]
    captured = []
    class FakeClient:
        def chat(self, messages, tools=None):
            captured.append([dict(message) for message in messages])
            return responses.pop(0)
    monkeypatch.setattr(core, "client", FakeClient())
    plan = core._create_plan_with_retries("Составь план")
    assert len(captured) == 2
    assert "Previous plan validation failed:" in captured[1][-1]["content"]
    assert "Correct the plan" in captured[1][-1]["content"]
    assert validate_plan(plan)


def test_planner_decision_first_phase_contains_reason_without_followup_payload():
    decision = core._parse_step_decision(json.dumps({"decision": "revise_stage", "reason": "Текущий подход не дал результата"}))
    assert decision["decision"] == "revise_step"
    assert decision["reason"] == "Текущий подход не дал результата"
    assert "task_prompt" not in decision
    assert "verification" not in decision


def test_planner_followup_is_branch_specific():
    decision = core._parse_step_decision(json.dumps({
        "decision": "continue", "reason": "Нужно уточнить аспект",
        "task_prompt": "Продолжи работу с учётом уточнения",
    }))
    assert decision["decision"] == "continue_step"
    assert decision["task_prompt"] == "Продолжи работу с учётом уточнения"


def test_text_plan_is_normalized_without_acceptance_criteria():
    parsed = core._parse_plan_json("1. Изучить проект\n2. Реализовать недостающие функции\n3. Проверить результат")
    plan = create_plan("Создать систему", parsed["steps"])
    assert validate_plan(plan)
    assert all("success_criteria" not in step for step in plan["steps"])


def test_nested_plan_bullets_are_details_not_separate_stages():
    response = """1. Исследование и подготовка
   - Изучить требования и ограничения
   - Подготовить окружение
2. Разработка ядра
   - Реализовать игровой цикл
   - Добавить обработку ввода
3. Игровая логика
   - Добавить противников
   - Реализовать волны
4. Интерфейс
   - Сделать HUD
   - Добавить меню
5. Проверка
   - Запустить тесты
   - Проверить сборку"""
    parsed = core._parse_plan_json(response)
    assert len(parsed["steps"]) == 5
    assert "Изучить требования" in parsed["steps"][0]["description"]
    assert "Подготовить окружение" in parsed["steps"][0]["description"]
    assert "Реализовать игровой цикл" in parsed["steps"][1]["description"]
    assert "Добавить противников" in parsed["steps"][2]["description"]
    assert "Запустить тесты" in parsed["steps"][4]["description"]

def test_plan_context_keeps_current_focus_without_rigid_stage_lock():
    plan = create_plan("Подготовить проект", [
        {"id": "stage_1", "description": "Создать структуру", "expected_result": "Каталоги созданы"},
        {"id": "stage_2", "description": "Подготовить данные", "expected_result": "CSV готов"},
    ])
    messages = [{"role": "system", "content": "base"}]
    core._sync_plan_context(messages, plan)
    context = next(m["content"] for m in messages if core.PLAN_CONTEXT_MARKER in m["content"])
    assert "Current focus: stage_1" in context
    assert "not a strict allowlist" in context
    assert "adjacent work" in context
    assert "Plan overview (orientation, not a rigid script)" in context
    assert "success criteria" not in context.lower()


def test_unindented_bullets_after_numbered_stage_headings_are_details():
    response = """1. Project Initialization and Architecture
- Create the project directory
- Set up index.html
- Initialize package.json
2. Core Game Engine and Rendering System
- Implement the main game loop
- Add canvas rendering
3. Player Mechanics and Controls
- Implement player movement
- Add keyboard controls"""
    parsed = core._parse_plan_json(response)
    assert len(parsed["steps"]) == 3
    assert parsed["steps"][0]["description"].splitlines() == [
        "Project Initialization and Architecture",
        "- Create the project directory",
        "- Set up index.html",
        "- Initialize package.json",
    ]
    assert parsed["steps"][1]["description"].splitlines() == [
        "Core Game Engine and Rendering System",
        "- Implement the main game loop",
        "- Add canvas rendering",
    ]
    assert parsed["steps"][2]["description"].splitlines() == [
        "Player Mechanics and Controls",
        "- Implement player movement",
        "- Add keyboard controls",
    ]


def test_standalone_unindented_bullet_list_remains_separate_stages():
    response = """- Initialize the project
- Implement the game loop
- Add player controls
- Build the production bundle"""
    parsed = core._parse_plan_json(response)
    assert len(parsed["steps"]) == 4
    assert [step["description"] for step in parsed["steps"]] == [
        "Initialize the project",
        "Implement the game loop",
        "Add player controls",
        "Build the production bundle",
    ]



def test_direct_plan_transition_control_tool_is_visible_only_in_direct_mode():
    direct = core.tools_for_task("task", execution_mode="simple")
    planned = core.tools_for_task("task", execution_mode="planned")
    direct_names = {item["function"]["name"] for item in direct}
    planned_names = {item["function"]["name"] for item in planned}

    assert "request_plan_transition" in direct_names
    assert "request_plan_transition" not in planned_names

    direct_scope = core._messages_with_tool_scope(
        [{"role": "system", "content": "base"}], direct
    )[1]["content"]
    assert "Control: request_plan_transition" in direct_scope



def test_project_knowledge_control_action_is_scoped_to_direct_and_linked_projects():
    direct_project = core.tools_for_task(
        "task", execution_mode="simple", allow_project_knowledge_update=True,
    )
    direct_subtask = core.tools_for_task(
        "task", execution_mode="simple", allow_project_knowledge_update=False,
    )
    planned_executor = core.tools_for_task(
        "task", execution_mode="planned", allow_project_knowledge_update=True,
    )

    names = lambda items: {item["function"]["name"] for item in items}
    assert "request_project_knowledge_update" in names(direct_project)
    assert "request_plan_transition" in names(direct_project)
    assert "request_plan_transition" in names(direct_subtask)
    assert "request_project_knowledge_update" not in names(direct_subtask)
    assert "request_project_knowledge_update" not in names(planned_executor)
    assert "request_plan_transition" not in names(planned_executor)


def test_progress_report_retries_compact_then_without_reasoning(monkeypatch):
    responses = [
        {"message": {"content": "truncated"}, "finish_reason": "length"},
        {"message": {"content": "still truncated"}, "finish_reason": "length"},
        {"message": {"content": "Completed: inspected src/main.py; build passed."}, "finish_reason": "stop"},
    ]
    calls = []

    def fake_chat(messages, tools=None, *, reasoning=True, model=None):
        calls.append({"messages": messages, "reasoning": reasoning, "tools": tools})
        return responses.pop(0)

    class FakeTaskClient:
        last_generation_stats = {}

    monkeypatch.setattr(core, "_client_chat", fake_chat)
    monkeypatch.setattr(core, "_task_client", lambda: FakeTaskClient())
    report = core._generate_stage_progress_report(
        [{"role": "system", "content": "executor"}],
        {"id": "stage_1", "description": "Inspect project"},
        "executor-model",
        reasoning=True,
    )

    assert report == "Completed: inspected src/main.py; build passed."
    assert [call["reasoning"] for call in calls] == [True, True, False]
    assert "Do NOT explain how the work should have been done" in calls[0]["messages"][-1]["content"]
    assert "very compact" in calls[1]["messages"][-1]["content"]
