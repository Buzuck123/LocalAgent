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
    monkeypatch.setattr(core.db, "record_debug_trace", lambda *args, **kwargs: None)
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



def test_planner_can_call_project_knowledge_refresh_tool(monkeypatch):
    task_id = "00000000-0000-0000-0000-000000000123"
    task = {
        "id": task_id, "project_id": "project-1", "conversation_id": "conversation-1",
        "checkpoint_json": "{}",
    }
    monkeypatch.setattr(core.db, "get_task", lambda _task_id: task)
    monkeypatch.setattr(core.db, "get_project", lambda _project_id: {"root_path": "/tmp/project"})
    monkeypatch.setattr(core.project_knowledge, "read_current", lambda _root: {
        "architecture.md": "Existing project map",
        "contracts.md": "",
        "decisions.md": "",
    })
    calls = []
    responses = [
        {"message": {
            "content": "",
            "tool_calls": [{
                "id": "call-refresh",
                "function": {
                    "name": "request_project_knowledge_update",
                    "arguments": json.dumps({"reason": "The project map is missing current entry points"}),
                },
            }],
        }},
        {"message": {"content": "1. Inspect requirements\n2. Implement the requested change"}},
    ]
    def fake_planner(messages, tools=None, *, reasoning=True, model=None):
        calls.append({"messages": list(messages), "tools": tools})
        return responses.pop(0)
    monkeypatch.setattr(core, "_planner_chat_with_reasoning_fallback", fake_planner)
    subtask_calls = []
    monkeypatch.setattr(
        core, "_run_project_knowledge_update_subtask",
        lambda _task_id, reason: subtask_calls.append((_task_id, reason)) or {"ok": True, "subtask_id": "child-1"},
    )
    token = core._CURRENT_MODEL_TASK_ID.set(task_id)
    try:
        plan = core._create_plan_with_retries("Build the project")
    finally:
        core._CURRENT_MODEL_TASK_ID.reset(token)

    assert len(plan["steps"]) == 2
    assert len(subtask_calls) == 1
    assert subtask_calls[0][0] == task_id
    assert "request_project_knowledge_update" in {
        item["function"]["name"] for item in calls[0]["tools"]
    }
    assert calls[1]["messages"][-1]["role"] == "tool"
    assert '"subtask_id": "child-1"' in calls[1]["messages"][-1]["content"]



def test_accepted_stage_knowledge_refresh_receives_automatic_changed_file_list(monkeypatch):
    task = {"id": "task-1", "project_id": "project-1", "conversation_id": "conversation-1"}
    monkeypatch.setattr(core.db, "get_task", lambda _task_id: task)
    monkeypatch.setattr(core, "_task_knowledge_host_root", lambda _task_id: "/tmp/project")
    monkeypatch.setattr(core.project_knowledge, "read_current", lambda _root: {
        "architecture.md": "# Architecture",
        "contracts.md": "",
        "decisions.md": "",
    })
    monkeypatch.setattr(core.project_knowledge, "save_handoff", lambda *args: None)
    applied = {}
    monkeypatch.setattr(
        core.project_knowledge, "apply_document_updates",
        lambda _root, updates: applied.update(updates),
    )
    calls = []
    responses = [
        {"message": {"content": "Accepted-stage factual handoff."}},
        {"message": {"content": '<knowledge file="architecture.md"># Current architecture</knowledge>'}},
    ]
    def fake_planner(messages, tools=None, *, reasoning=True, model=None):
        calls.append(messages)
        return responses.pop(0)
    monkeypatch.setattr(core, "_planner_chat_with_reasoning_fallback", fake_planner)
    changed_files = ["src/main.ts", "src/engine/index.ts", "vite.config.ts"]

    receipt = core._update_project_knowledge_after_stage(
        "task-1",
        {"id": "stage_1", "description": "Implement engine"},
        "Updated the engine and entry point.",
        None,
        changed_files=changed_files,
    )

    assert receipt["changed_files"] == changed_files
    assert applied["architecture.md"] == "# Current architecture"
    assert '"src/main.ts"' in calls[0][1]["content"]
    assert '"src/engine/index.ts"' in calls[1][1]["content"]
    writer_prompt = calls[1][0]["content"]
    assert "materially important project knowledge changes" in writer_prompt
    assert "formatting-only, mechanical, or minor syntax edits" in writer_prompt
    assert "changed_files as a scope hint" in writer_prompt
    assert "does not by itself require one" in writer_prompt
    assert "For EVERY path in changed_files" not in writer_prompt



def test_project_knowledge_refresh_creates_non_recursive_read_only_direct_subtask(monkeypatch):
    parent_id = "00000000-0000-0000-0000-000000000123"
    parent = {
        "id": parent_id, "project_id": "project-1", "conversation_id": "conversation-1",
        "checkpoint_json": json.dumps({"reasoning": False, "planner_model": "planner-model"}),
    }
    child = {"id": "child-task", "status": "completed", "result": "Verified map of src/main.ts and src/engine/index.ts."}
    monkeypatch.setattr(core.db, "get_task", lambda task_id: parent if task_id == parent_id else child)
    monkeypatch.setattr(core.db, "get_project", lambda _project_id: {"container_root": "/host-workspace/projects/demo"})
    monkeypatch.setattr(core, "_task_project_root", lambda _task_id: "/host-workspace/projects/demo")
    monkeypatch.setattr(core, "_task_knowledge_host_root", lambda _task_id: "/tmp/project")
    monkeypatch.setattr(core.project_knowledge, "read_current", lambda _root: {"architecture.md": "Old map"})
    submit_calls = []
    monkeypatch.setattr(
        core.agent, "submit",
        lambda *args, **kwargs: submit_calls.append((args, kwargs)) or {"id": "child-task"},
    )
    monkeypatch.setattr(
        core, "_update_project_knowledge_after_stage",
        lambda *args, **kwargs: {"updated_documents": ["architecture.md"], "changed_files": []},
    )

    result = core._run_project_knowledge_update_subtask(parent_id, "Refresh stale project paths")

    assert result["ok"] is True
    args, kwargs = submit_calls[0]
    assert args[0] == "conversation-1"
    assert kwargs["initial_mode"] == "simple"
    assert kwargs["project_id"] == "project-1"
    assert kwargs["reasoning"] is False
    assert kwargs["internal_task_metadata"]["project_knowledge_subtask"] is True
    assert "Do not implement, fix, refactor, create, edit, rename, move, or delete" in args[1]
    assert "Existing Project Knowledge" in args[1]

    parent["checkpoint_json"] = json.dumps({"project_knowledge_subtask": True})
    denied = core._run_project_knowledge_update_subtask(parent_id, "recursive")
    assert denied["ok"] is False
    assert "cannot create another" in denied["error"]
    assert len(submit_calls) == 1


def test_progress_report_recovery_compacts_and_retries_shared_report_cycle(monkeypatch):
    reports = [None, "Completed the remaining Direct work; build passed."]
    report_calls = []
    compactions = []

    def fake_report(messages, stage, model, reasoning=True):
        report_calls.append((stage, model, reasoning))
        return reports.pop(0)

    def fake_compact(messages, state, task, goal, model):
        compactions.append((goal, model))
        messages[:] = [{"role": "system", "content": "compacted"}]

    monkeypatch.setattr(core, "_generate_stage_progress_report", fake_report)
    monkeypatch.setattr(core, "_compact_history_for_progress_report", fake_compact)
    messages = [{"role": "system", "content": "direct history"}]
    state = {}
    task = {"user_message": "Fix the project"}

    report = core._generate_stage_progress_report_with_recovery(
        messages, {"id": "direct_execution", "task_prompt": "Fix the project"},
        state, task, reasoning=True, model="executor-model",
    )

    assert report == "Completed the remaining Direct work; build passed."
    assert len(report_calls) == 2
    assert compactions == [("Fix the project", "executor-model")]
    assert messages == [{"role": "system", "content": "compacted"}]


def test_new_executor_assignment_resets_stage_round_budget():
    state = {"round": 47, "other_checkpoint_value": "preserved"}

    round_index = core._reset_executor_stage_round_budget(state)

    assert round_index == 0
    assert state["round"] == 0
    assert state["other_checkpoint_value"] == "preserved"
