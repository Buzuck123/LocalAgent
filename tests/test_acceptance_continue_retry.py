import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import agent.core as core


def test_failed_acceptance_check_forces_retry_even_if_reviewer_says_continue(tmp_path, monkeypatch):
    database_path = tmp_path / "acceptance_continue.sqlite3"
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.setattr(core.db, "settings", SimpleNamespace(database_path=database_path))
    monkeypatch.setattr(core, "settings", SimpleNamespace(
        max_tool_rounds=15, auto_resume_tasks=False, workspace_path=workspace,
        ollama_context_fallback=32768,
    ))
    core.db.init_db()
    conversation = core.db.create_conversation("Acceptance continue test")
    task = core.db.create_task(conversation["id"], "Разработай проект и создай файл с точным текстом")

    expected = "Проект: Planning Test\\nСтатус: выполнен"
    plan_response = {"steps": [{
        "id": "step_1",
        "description": "Создать task.txt с точным содержимым",
        "expected_result": "Файл содержит точный текст",
        "success_criteria": ["Файл содержит требуемый текст"],
        "acceptance_check": {"type": "file_contains", "path": "task.txt", "text": expected},
    }, {
        "id": "step_2",
        "description": "Подготовить итоговое сообщение",
        "expected_result": "Результат работы кратко описан",
        "completion_mode": "response",
        "success_criteria": ["Пользователь получил краткий итог"],
    }]}
    continue_response = {
        "decision": "continue_step", "reason": "Нужно продолжить",
        "task_prompt": "Продолжи работу.",
    }
    complete_response = {
        "decision": "complete_step", "reason": "Файл подтверждён",
        "verification": "Файл прочитан и подтверждён",
        "final_answer": "Файл создан и проверен.",
    }

    class FakeClient:
        def __init__(self):
            self.execution_calls = 0
            self.review_calls = 0

        def chat(self, messages, tools=None):
            system = "\n".join(
                str(item.get("content", "")) for item in messages
                if isinstance(item, dict) and item.get("role") == "system"
            )
            if core.PLAN_SYSTEM_PROMPT in system:
                return {"message": {"content": json.dumps(plan_response, ensure_ascii=False)}}
            if core.STEP_TASK_PROMPT_SYSTEM in system:
                return {"message": {"content": json.dumps({"task_prompt": "Создай task.txt"}, ensure_ascii=False)}}
            if core.STEP_REVIEW_SYSTEM_PROMPT in system:
                self.review_calls += 1
                decision = continue_response if self.review_calls == 1 else complete_response
                return {"message": {"content": json.dumps(decision, ensure_ascii=False)}}
            self.execution_calls += 1
            if self.execution_calls == 1:
                return {"message": {"role": "assistant", "content": "", "tool_calls": [{"function": {
                    "name": "terminal", "arguments": {"command": "printf '%s' 'wrong content' > task.txt"}
                }}]}}
            if self.execution_calls == 2:
                return {"message": {"role": "assistant", "content": "Файл почти готов."}}
            if self.execution_calls == 3:
                return {"message": {"role": "assistant", "content": "", "tool_calls": [{"function": {
                    "name": "terminal", "arguments": {"command": "printf '%s' '" + expected + "' > task.txt"}
                }}]}}
            if self.execution_calls == 4:
                return {"message": {"role": "assistant", "content": "", "tool_calls": [{"function": {
                    "name": "terminal", "arguments": {"command": "grep -F -- '" + expected + "' task.txt"}
                }}]}}
            return {"message": {"role": "assistant", "content": "Файл создан и проверен."}}

    fake = FakeClient()
    monkeypatch.setattr(core, "client", fake)

    def fake_dispatch(name, args, **kwargs):
        assert name == "terminal"
        command = args["command"]
        import re
        executable = re.sub(r"^cd /host-workspace/(?:projects|work)/[^ ]+ && ", "", command, count=1)
        current_task = core.db.get_task(task["id"])
        project = core.db.get_project(current_task["project_id"])
        project_root = Path(project["root_path"])
        project_root.mkdir(parents=True, exist_ok=True)
        result = subprocess.run(["bash", "-lc", executable], cwd=project_root,
                                capture_output=True, text=True, check=False)
        return {"command": command, "stdout": result.stdout, "stderr": result.stderr,
                "exit_code": result.returncode, "timed_out": False}

    monkeypatch.setattr(core, "dispatch_tool", fake_dispatch)
    from agent.sandbox_manager import sandbox_manager
    monkeypatch.setattr(
        sandbox_manager, "execute",
        lambda conversation_id, command, **kwargs: {
            "stdout": "", "stderr": "", "exit_code": 0, "timed_out": False,
        },
    )
    monkeypatch.setattr(
        core, "_git_task_checkpoint",
        lambda conversation_id, task_id, label, **kwargs: {
            "root": f"/host-workspace/work/{task_id}", "rollback": kwargs.get("rollback", False),
            "output": "test checkpoint",
        },
    )
    core.Agent()._run_task(task["id"], core.TaskControl())

    saved = core.db.get_task(task["id"])
    checkpoint = json.loads(saved["checkpoint_json"])
    assert saved["status"] == "completed", saved
    project = core.db.get_project(core.db.get_task(task["id"])["project_id"])
    assert (Path(project["root_path"]) / "task.txt").read_text(encoding="utf-8") == expected
    assert checkpoint["plan"]["steps"][0]["status"] == "completed"
    assert checkpoint.get("step_attempts", {}).get("step_1", 0) == 0
    assert fake.execution_calls >= 5
    assert fake.review_calls >= 2
