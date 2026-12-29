import json
import subprocess
import uuid
from pathlib import Path
from types import SimpleNamespace

import agent.core as core


def test_planner_review_accepts_and_checkpoints_stages(tmp_path, monkeypatch):
    database_path = tmp_path / "integration.sqlite3"
    workspace = tmp_path / "workspace"
    workspace.mkdir()

    monkeypatch.setattr(
        core.db, "settings", SimpleNamespace(database_path=database_path)
    )
    monkeypatch.setattr(
        core, "settings",
        SimpleNamespace(
            max_tool_rounds=10,
            auto_resume_tasks=False,
            workspace_path=workspace,
            ollama_context_fallback=65536,
        ),
    )
    # Injected clients use the deterministic route hook; this test explicitly
    # exercises Plan rather than the unrelated Direct-vs-Plan model selector.
    monkeypatch.setattr(core, "classify_execution_mode", lambda *args, **kwargs: "planned")

    core.db.init_db()
    conversation = core.db.create_conversation("Plan integration test")
    project_root = workspace / "work" / "projects" / "integration-test"
    project_root.mkdir(parents=True)
    project = core.db.create_project(
        "Integration Test", str(project_root),
        container_root="/host-workspace/projects/integration-test",
    )
    core.project_knowledge.initialize(project_root)
    task = core.db.create_task(
        conversation["id"], "Создай два тестовых файла и проверь результат",
        project_id=project["id"],
    )

    planned_steps = {
        "steps": [
            {
                "id": "step_1",
                "description": "Создать первый файл",
                "expected_result": "first.txt содержит VERIFIED",
            },
            {
                "id": "step_2",
                "description": "Создать второй файл",
                "expected_result": "second.txt существует",
            },
        ]
    }
    # The controller may make additional LLM requests to prepare a stage
    # prompt. Drive this fake by the purpose of each request and by commands
    # actually executed, not by brittle absolute call numbers.
    tool_commands = [
        "printf '%s' 'VERIFIED' > first.txt",
        "grep -F -- VERIFIED first.txt",
        "printf '%s' 'SECOND FILE' > second.txt",
        "test -f second.txt",
    ]

    class FakeClient:
        def __init__(self):
            self.calls = 0
            self.plan_requests = 0
            self.step_prompt_requests = 0
            self.review_requests = 0

        @staticmethod
        def _message(content, tool_calls=None):
            message = {"role": "assistant", "content": content}
            if tool_calls is not None:
                message["tool_calls"] = tool_calls
            return {"message": message}

        def chat(self, messages, tools=None):
            self.calls += 1
            system_text = "\n".join(
                str(item.get("content", ""))
                for item in messages
                if isinstance(item, dict) and item.get("role") == "system"
            )

            if core.PLAN_SYSTEM_PROMPT in system_text:
                self.plan_requests += 1
                return self._message(json.dumps(planned_steps, ensure_ascii=False))

            if "You are Context Builder for LocalAgent" in system_text:
                return self._message("# Stage Context\\n\\nUse the selected project root.")
            if "Prepare a concise working instruction" in system_text:
                self.step_prompt_requests += 1
                return self._message(json.dumps({
                    "task_prompt": "Создай требуемый файл и выполни указанную проверку."
                }, ensure_ascii=False))

            if core.STAGE_REVIEWER_SYSTEM_PROMPT in system_text:
                self.review_requests += 1
                decision = {
                    "decision": "accept",
                    "reason": "Результат этапа подтверждён",
                }
                return self._message(json.dumps(decision, ensure_ascii=False))

            # FakeRuntime is the source of truth for which actions have run.
            executed = set(runtime.commands)
            if tool_commands[0] not in executed:
                command = tool_commands[0]
            elif tool_commands[1] not in executed:
                command = tool_commands[1]
            elif tool_commands[2] not in executed:
                command = tool_commands[2]
            elif tool_commands[3] not in executed:
                command = tool_commands[3]
            else:
                return self._message("Оба файла созданы и проверены.")

            assert isinstance(tools, list)
            assert any(
                item.get("function", {}).get("name") == "terminal"
                for item in tools
            )
            return self._message("", [{
                "function": {
                    "name": "terminal", "arguments": {"command": command}
                }
            }])

    fake_client = FakeClient()
    monkeypatch.setattr(core, "client", fake_client)

    # Exercise the actual Sandbox Manager -> SandboxRuntime boundary. Only the
    # remote runtime is replaced; terminal orchestration and tool dispatch remain real.
    from agent.sandbox_manager import sandbox_manager

    class FakeRuntime:
        def __init__(self):
            self.operations = {}
            self.commands = []

        def _host_command(self, command):
            import re
            current_task = core.db.get_task(task["id"])
            project = core.db.get_project(current_task["project_id"])
            project_root = Path(project["root_path"])
            project_root.mkdir(parents=True, exist_ok=True)
            return re.sub(
                r"""/host-workspace/(?:projects|tasks|work)/[^'" ]+""", str(project_root), command
            )

        def run(self, command, *, session="main", timeout=None):
            result = subprocess.run(
                ["bash", "-c", self._host_command(command)], cwd=workspace,
                capture_output=True, text=True, check=False,
            )
            return {
                "stdout": result.stdout, "stderr": result.stderr,
                "exit_code": result.returncode, "timed_out": False,
                "shell_recovered": False,
            }

        def start_operation(self, command, *, session="main", timeout=None,
                            idempotency_key=None):
            operation_id = str(uuid.uuid4())
            # SandboxManager prepends environment/diagnostic exports before
            # the controller's project-root command. Remove those wrappers so
            # the ledger records the raw Executor command used by FakeClient.
            original_command = command
            for prefix in (
                "export GIT_PAGER=cat PAGER=cat GIT_TERMINAL_PROMPT=0",
                "export PS2='__LOCALAGENT_BASH_CONTINUATION__'",
            ):
                marker = prefix + "\n"
                if original_command.startswith(marker):
                    original_command = original_command[len(marker):]
            import re
            original_command = re.sub(
                r"^cd\s+(?:'[^']+'|\S+)\s+&&\s+",
                "", original_command, count=1,
            )
            self.commands.append(original_command)
            result = subprocess.run(
                ["bash", "-c", self._host_command(command)], cwd=workspace,
                capture_output=True, text=True, check=False,
            )
            self.operations[operation_id] = {
                "state": "completed",
                "output": result.stdout + result.stderr,
                "exit_code": result.returncode,
                "next_cursor": len(result.stdout + result.stderr),
            }
            return {"operation_id": operation_id, "state": "running"}

        def get_operation(self, operation_id, *, session="main", cursor=0,
                          max_output_chars=65536, wait_timeout=0.0):
            return dict(self.operations[operation_id])

        def ensure_session(self, session="main"):
            return False

    runtime = FakeRuntime()
    monkeypatch.setattr(sandbox_manager, "get_runtime", lambda conversation_id: runtime)
    monkeypatch.setattr(sandbox_manager, "_active_operations", {})
    monkeypatch.setattr(sandbox_manager, "_new_sessions", set())
    monkeypatch.setattr(
        sandbox_manager, "_find_persisted_active_operation", lambda conversation_id: None
    )

    agent = core.Agent()
    agent._run_task(task["id"], core.TaskControl())

    saved_task = core.db.get_task(task["id"])
    assert saved_task["status"] == "completed", (
        f"Task error: {saved_task.get('error')}\\n"
        f"Runtime commands: {runtime.commands}\\n"
        f"Task: {saved_task}"
    )
    assert saved_task["result"] == "Оба файла созданы и проверены."
    assert runtime.commands == tool_commands

    project = core.db.get_project(core.db.get_task(task["id"])["project_id"])
    project_root = Path(project["root_path"])
    assert (project_root / "first.txt").read_text(encoding="utf-8") == "VERIFIED"
    assert (project_root / "second.txt").read_text(encoding="utf-8") == "SECOND FILE"

    checkpoint = json.loads(saved_task["checkpoint_json"])
    plan = checkpoint["plan"]
    assert checkpoint["phase"] == "completed"
    assert checkpoint["execution_mode"] == "planned"
    assert plan["status"] == "completed"
    assert [step["status"] for step in plan["steps"]] == ["completed", "completed"]
    assert all(
        isinstance(step.get("review_reason"), str) and step["review_reason"].strip()
        for step in plan["steps"]
    )
    assert fake_client.plan_requests == 1
    assert fake_client.review_requests == 2
