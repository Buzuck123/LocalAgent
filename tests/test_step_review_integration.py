import json
from types import SimpleNamespace

import agent.core as core


def test_model_reviews_step_result_before_task_completes(tmp_path, monkeypatch):
    database_path = tmp_path / "review.sqlite3"
    workspace = tmp_path / "workspace"
    workspace.mkdir()

    monkeypatch.setattr(
        core.db, "settings", SimpleNamespace(database_path=database_path)
    )
    monkeypatch.setattr(
        core,
        "settings",
        SimpleNamespace(
            max_tool_rounds=10,
            auto_resume_tasks=False,
            workspace_path=workspace,
            ollama_context_fallback=65536,
        ),
    )

    core.db.init_db()
    conversation = core.db.create_conversation("Step review test")
    task = core.db.create_task(conversation["id"], "Подготовь краткий анализ проекта в несколько этапов")

    plan_response = {"steps": [{
        "id": "step_1",
        "description": "Подготовить анализ",
        "expected_result": "Получен краткий анализ",
        "completion_mode": "response",
        "success_criteria": ["Анализ содержит вывод по запросу"],
    }, {
        "id": "step_2",
        "description": "Сформулировать итоговый вывод",
        "expected_result": "Итоговый вывод сформулирован",
        "completion_mode": "response",
        "success_criteria": ["Итоговый вывод дан пользователю"],
    }]}
    # Phase one contains only the decision and reason; acceptance needs no follow-up.
    review_response = {
        "decision": "accept",
        "reason": "Результат соответствует критерию",
    }

    class FakeClient:
        def __init__(self):
            self.calls = []

        def chat(self, messages, tools=None):
            self.calls.append((messages, tools))
            if len(self.calls) == 1:
                assert tools is None
                return {"message": {"content": json.dumps(plan_response, ensure_ascii=False)}}
            if messages and messages[0].get("content") == core.STAGE_REVIEWER_SYSTEM_PROMPT:
                return {"message": {"content": json.dumps(review_response, ensure_ascii=False)}}
            return {"message": {"role": "assistant", "content": "Вывод: задача решается таким способом."}}

    fake_client = FakeClient()
    monkeypatch.setattr(core, "client", fake_client)

    agent = core.Agent()
    agent._run_task(task["id"], core.TaskControl())

    saved_task = core.db.get_task(task["id"])
    checkpoint = json.loads(saved_task["checkpoint_json"])
    assert saved_task["status"] == "completed", saved_task.get("error") or saved_task.get("result") or saved_task
    assert saved_task["result"]
    assert checkpoint["plan"]["status"] == "completed"
    assert checkpoint["plan"]["steps"][0]["review_reason"] == "Результат соответствует критерию"
    assert checkpoint["last_step_decision"]["decision"] == "complete_step"
    review_calls = [
        index for index, (messages, _tools) in enumerate(fake_client.calls)
        if any(
            message.get("role") == "system"
            and core.STAGE_REVIEWER_SYSTEM_PROMPT in str(message.get("content", ""))
            for message in messages
        )
    ]
    assert review_calls, "The model must review the step before task completion"


def test_plan_revision_preserves_completed_progress(tmp_path, monkeypatch):
    database_path = tmp_path / "revision.sqlite3"
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.setattr(
        core.db, "settings", SimpleNamespace(database_path=database_path)
    )
    monkeypatch.setattr(
        core,
        "settings",
        SimpleNamespace(
            max_tool_rounds=15,
            auto_resume_tasks=False,
            workspace_path=workspace,
            ollama_context_fallback=65536,
        ),
    )
    core.db.init_db()
    conversation = core.db.create_conversation("Plan revision test")
    task = core.db.create_task(conversation["id"], "Подготовь результат адаптивно")

    initial_plan = {"steps": [
        {
            "id": "step_1",
            "description": "Изучить исходные данные",
            "expected_result": "Сформулированы исходные выводы",
            "completion_mode": "response",
            "success_criteria": ["Есть исходные выводы"],
        },
        {
            "id": "step_2",
            "description": "Использовать первоначальный подход",
            "expected_result": "Получен результат первоначальным способом",
            "success_criteria": ["Результат получен"],
        },
    ]}

    class FakeClient:
        def __init__(self):
            self.review_index = 0
            self.execution_index = 0

        def chat(self, messages, tools=None):
            system = "\n".join(str(m.get("content", "")) for m in messages if isinstance(m, dict) and m.get("role") == "system")
            if "Create a concise execution plan" in system:
                return {"message": {"content": json.dumps(initial_plan, ensure_ascii=False)}}
            if core.STEP_TASK_PROMPT_SYSTEM in system:
                return {"message": {"content": json.dumps({
                    "task_prompt": "Выполни текущий этап и оцени результат."
                }, ensure_ascii=False)}}
            if "You are LocalAgent's Planner. Produce a revised route" in system:
                return {"message": {"content": json.dumps({"plan_update": {"steps": [{
                    "id": "step_3",
                    "description": "Применить альтернативный подход",
                    "expected_result": "Получен результат альтернативным способом",
                    "dependencies": ["step_1"],
                }]}}, ensure_ascii=False)}}
            if core.STAGE_REVIEWER_SYSTEM_PROMPT in system:
                self.review_index += 1
                if self.review_index == 1:
                    decision = {"decision": "accept", "reason": "Исходные выводы получены"}
                elif self.review_index == 2:
                    decision = {"decision": "revise_plan", "reason": "Первоначальный подход не подходит"}
                else:
                    decision = {"decision": "accept", "reason": "Альтернативный результат подтверждён"}
                return {"message": {"content": json.dumps(decision, ensure_ascii=False)}}
            self.execution_index += 1
            text = (
                "Исходные выводы сформулированы."
                if self.execution_index == 1
                else "Первоначальный подход не сработал."
                if self.execution_index == 2
                else "Альтернативный результат получен."
            )
            return {"message": {"role": "assistant", "content": text}}

    monkeypatch.setattr(core, "client", FakeClient())
    core.Agent()._run_task(task["id"], core.TaskControl())

    saved_task = core.db.get_task(task["id"])
    checkpoint = json.loads(saved_task["checkpoint_json"])
    plan = checkpoint["plan"]
    assert saved_task["status"] == "completed", saved_task.get("error") or saved_task.get("result") or saved_task
    assert [step["id"] for step in plan["steps"]] == ["step_1", "adaptive_1_step_1"]
    assert plan["steps"][0]["status"] == "completed"
    assert "completion_mode" not in plan["steps"][0]
    assert plan["steps"][1]["status"] == "completed"
    assert plan["steps"][1]["dependencies"] == ["step_1"]
    assert "completion_mode" not in plan["steps"][1]
    assert plan["status"] == "completed"
    assert checkpoint["last_plan_revision_reason"] == "Первоначальный подход не подходит"



def test_parse_accept_decision_requires_only_decision_and_reason():
    decision = core._parse_step_decision(json.dumps({
        "decision": "accept",
        "reason": "Все критерии этапа выполнены",
    }, ensure_ascii=False))

    assert decision["decision"] == "complete_step"
    assert decision["reason"] == "Все критерии этапа выполнены"


def test_resume_retries_pending_stage_review_without_rerunning_executor(tmp_path, monkeypatch):
    database_path = tmp_path / "review-recovery.sqlite3"
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.setattr(core.db, "settings", SimpleNamespace(database_path=database_path))
    monkeypatch.setattr(
        core, "settings",
        SimpleNamespace(max_tool_rounds=12, auto_resume_tasks=False, workspace_path=workspace, ollama_context_fallback=65536),
    )
    core.db.init_db()
    conversation = core.db.create_conversation("Stage review recovery")
    task = core.db.create_task(conversation["id"], "Выполни задачу в два этапа")
    # Exercise the Planner-Executor path explicitly; this short test prompt may
    # otherwise be classified as Direct and receive the synthetic simple_action stage.
    monkeypatch.setattr(core, "classify_execution_mode", lambda *_args, **_kwargs: "planned")

    plan = {"steps": [
        {"id": "step_1", "description": "Первый этап", "expected_result": "Первый результат"},
        {"id": "step_2", "description": "Второй этап", "expected_result": "Второй результат"},
    ]}

    class FakeClient:
        def __init__(self):
            self.executor_calls = 0
            self.executor_stage_calls = {}
            self.review_calls = 0

        def chat(self, messages, tools=None):
            system = "\n".join(
                str(m.get("content", "")) for m in messages
                if isinstance(m, dict) and m.get("role") == "system"
            )
            if core.PLAN_SYSTEM_PROMPT in system:
                return {"message": {"content": json.dumps(plan, ensure_ascii=False)}}
            if core.STEP_TASK_PROMPT_SYSTEM in system:
                return {"message": {"content": json.dumps({
                    "task_prompt": "Выполни только текущий этап."
                }, ensure_ascii=False)}}
            if core.STAGE_REVIEWER_SYSTEM_PROMPT in system:
                self.review_calls += 1
                if self.review_calls == 1:
                    raise RuntimeError("temporary Planner provider failure")
                return {"message": {"content": json.dumps({
                    "decision": "accept", "reason": "Результат этапа подтверждён"
                }, ensure_ascii=False)}}
            if "PLANNER-EXECUTOR MODE: You are the Executor for one independent stage." in system:
                self.executor_calls += 1
                stage_name = json.loads(messages[-1]["content"])["stage"]
                self.executor_stage_calls[stage_name] = self.executor_stage_calls.get(stage_name, 0) + 1
                return {"message": {"role": "assistant", "content": f"Отчёт Executor {self.executor_calls}"}}
            raise AssertionError(f"Unexpected model request in recovery test: {system[:1200]}")

    fake_client = FakeClient()
    monkeypatch.setattr(core, "client", fake_client)
    agent = core.Agent()
    agent._run_task(task["id"], core.TaskControl())

    failed_task = core.db.get_task(task["id"])
    checkpoint = json.loads(failed_task["checkpoint_json"])
    assert failed_task["status"] == "paused"
    assert checkpoint["pending_stage_review"]["step_id"] == "step_1"
    assert checkpoint["pending_stage_review"]["report"] == "Отчёт Executor 1"
    assert fake_client.executor_calls == 1
    assert fake_client.executor_stage_calls == {"Первый этап": 1}

    agent.resume(task["id"])
    worker = agent.threads.get(task["id"])
    if worker:
        worker.join(timeout=15)
        assert not worker.is_alive(), "resumed task worker did not finish"
    resumed_task = core.db.get_task(task["id"])
    checkpoint = json.loads(resumed_task["checkpoint_json"])
    assert checkpoint.get("pending_stage_review") is None
    assert [step["status"] for step in checkpoint["plan"]["steps"]] == ["completed", "completed"]
    assert checkpoint["plan"]["steps"][0]["review_reason"] == "Результат этапа подтверждён"
    assert fake_client.executor_calls == 2
    assert fake_client.executor_stage_calls == {"Первый этап": 1, "Второй этап": 1}
    assert fake_client.review_calls >= 2


def test_stage_review_payload_contains_only_goal_plan_expectation_and_executor_report(monkeypatch):
    goal = "Полное исходное задание. " * 800
    step = {
        "id": "step_1",
        "description": "Подготовить архитектуру",
        "expected_result": "Архитектура подготовлена",
        "task_prompt": "Инструкция Executor. " * 100,
        "context_package": "Большой контекст проекта. " * 500,
        "dependencies": [],
        "status": "in_progress",
        "review_reason": "Не передавать принятое описание",
    }
    plan = {
        "version": 1,
        "goal": goal,
        "status": "in_progress",
        "current_step_id": "step_1",
        "steps": [step, {
            "id": "step_2",
            "description": "Реализовать механику",
            "expected_result": "Механика реализована",
            "task_prompt": "Вторая инструкция",
            "context_package": "Второй большой контекст",
            "dependencies": ["step_1"],
            "status": "pending",
            "review_reason": "Не передавать",
        }],
    }
    captured = []

    def fake_client_chat(messages, tools=None, **kwargs):
        captured.append(messages)
        return {"message": {"content": json.dumps({
            "decision": "accept",
            "reason": "Результат соответствует ожиданиям",
        }, ensure_ascii=False)}}

    monkeypatch.setattr(core, "_client_chat", fake_client_chat)
    decision = core._review_step(
        plan,
        step,
        "Краткий отчёт Executor",
    )

    reference_payload_text = captured[0][1]["content"]
    payload_text = captured[0][2]["content"]
    payload = json.loads(reference_payload_text)
    stage_payload = json.loads(payload_text)
    assert decision["decision"] == "complete_step"
    assert reference_payload_text.count(goal) == 1
    assert payload == {
        "original_user_task": goal,
        "plan": {
            "steps": [
                {
                    "id": "step_1",
                    "description": "Подготовить архитектуру",
                    "expected_result": "Архитектура подготовлена",
                    "dependencies": [],
                    "status": "in_progress",
                },
                {
                    "id": "step_2",
                    "description": "Реализовать механику",
                    "expected_result": "Механика реализована",
                    "dependencies": ["step_1"],
                    "status": "pending",
                },
            ]
        },
        "executor_report": {
            "source": "Executor LLM",
            "type": "stage_completion_report",
            "content": "Краткий отчёт Executor",
        },
        "task_project_root": None,
        "revision_required": None,
    }
    assert stage_payload["current_stage"] == {
        "id": "step_1",
        "description": "Подготовить архитектуру",
        "expected_result": "Архитектура подготовлена",
    }
    combined_payload_text = reference_payload_text + payload_text
    assert "context_package" not in combined_payload_text
    assert "task_prompt" not in combined_payload_text
    assert "review_reason" not in combined_payload_text
    assert "completed_stage_results" not in combined_payload_text
    assert "planning_context" not in combined_payload_text
    assert "Большой контекст проекта." not in combined_payload_text
    assert "Инструкция Executor." not in combined_payload_text
    assert len(reference_payload_text) < 30000
