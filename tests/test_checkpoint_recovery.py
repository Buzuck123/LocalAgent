import json
import threading
import pytest
from pathlib import Path
from types import SimpleNamespace

import agent.core as core


def make_agent():
    agent = core.Agent.__new__(core.Agent)
    agent._lock = threading.RLock()
    agent.controls = {}
    agent.threads = {}
    return agent


def test_ambiguous_tool_is_not_repeated(monkeypatch):
    checkpoint = {
        "version": 4,
        "round": 0,
        "phase": "tool_running",
        "messages": [{"role": "user", "content": "Создай файл"}],
        "pending_calls": [{"name": "terminal", "arguments": {
            "command": "printf test > result.txt"
        }}],
        "next_tool_index": 0,
        "current_tool": {
            "index": 0,
            "name": "terminal",
            "arguments": {"command": "printf test > result.txt"},
        },
    }
    task = {
        "id": "task-ambiguous",
        "conversation_id": "conversation-1",
        "user_message": "Создай файл",
        "checkpoint_json": json.dumps(checkpoint),
    }
    updates = []
    dispatched = []

    monkeypatch.setattr(core.db, "get_task", lambda task_id: task)
    monkeypatch.setattr(
        core.db,
        "update_task",
        lambda task_id, **fields: updates.append(fields),
    )
    monkeypatch.setattr(
        core,
        "dispatch_tool",
        lambda name, args: dispatched.append((name, args)),
    )

    agent = make_agent()
    agent._run_task(task["id"], core.TaskControl())

    assert dispatched == []
    assert any(u.get("status") == "interrupted" for u in updates)
    assert any(
        "Повторный запуск запрещён" in u.get("error", "")
        for u in updates
    )


def test_pending_tool_resumes_and_continues(monkeypatch):
    checkpoint = {
        "version": 4,
        "execution_mode": "simple",
        "round": 0,
        "phase": "tools_pending",
        "messages": [
            {"role": "system", "content": "system"},
            {"role": "user", "content": "Создай файл"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "function": {
                        "name": "terminal",
                        "arguments": {
                            "command": "printf test > result.txt",
                        },
                    }
                }],
            },
        ],
        "pending_calls": [{
            "name": "terminal",
            "arguments": {"command": "printf test > result.txt"},
        }],
        "next_tool_index": 0,
    }
    task = {
        "id": "11111111-1111-4111-8111-111111111111",
        "conversation_id": "conversation-1",
        "user_message": "Создай файл",
        "checkpoint_json": json.dumps(checkpoint),
    }
    history = [{"role": "user", "content": "Создай файл"}]
    updates = []
    dispatched = []
    chat_calls = []

    monkeypatch.setattr(core.db, "get_task", lambda task_id: task)
    monkeypatch.setattr(
        core.db,
        "update_task",
        lambda task_id, **fields: updates.append(fields),
    )

    monkeypatch.setattr(
        core.db,
        "create_tool_operation",
        lambda operation_id, task_id, tool_name, arguments=None: {
            "operation_id": operation_id,
            "task_id": task_id,
            "tool_name": tool_name,
            "status": "running",
            "result_json": None,
        },
    )
    monkeypatch.setattr(
        core.db,
        "complete_tool_operation",
        lambda operation_id, result: {
            "operation_id": operation_id,
            "status": "completed",
            "result_json": json.dumps(result, ensure_ascii=False),
        },
    )

    def add_message(cid, role, content):
        history.append({"role": role, "content": content})

    monkeypatch.setattr(core.db, "add_message", add_message)
    monkeypatch.setattr(
        core.db,
        "get_messages",
        lambda cid, limit=100: history[-limit:],
    )

    def fake_dispatch(name, args, **kwargs):
        # Sandbox dispatch receives conversation_id and idempotency_key
        # from the current terminal runtime adapter.
        dispatched.append((name, args))
        return {"command": args["command"], "exit_code": 0, "timed_out": False}

    monkeypatch.setattr(core, "dispatch_tool", fake_dispatch)

    class FakeClient:
        def chat(self, messages, tools):
            chat_calls.append(messages)
            return {
                "message": {
                    "role": "assistant",
                    "content": "Файл создан.",
                }
            }

    monkeypatch.setattr(core, "client", FakeClient())
    monkeypatch.setattr(core, "settings", SimpleNamespace(max_tool_rounds=3, auto_resume_tasks=False, ollama_context_fallback=32768, workspace_path=Path.cwd() / "workspace"))
    # Diagnostics are optional and must not block checkpoint recovery.
    monkeypatch.setattr(
        core.db,
        "record_debug_trace",
        lambda *args, **kwargs: (_ for _ in ()).throw(OSError("debug trace unavailable")),
    )

    agent = make_agent()
    agent._run_task(task["id"], core.TaskControl())

    assert len(dispatched) == 1, updates
    assert dispatched[0][0] == "terminal"
    assert dispatched[0][1]["command"] == "printf test > result.txt"
    assert len(chat_calls) == 1
    assert any(u.get("status") == "completed" for u in updates)
    assert any(
        u.get("result") == "Файл создан."
        for u in updates
    )
    terminal_receipts = [
        m for m in chat_calls[0]
        if m.get("role") == "tool" and m.get("tool_name") == "terminal"
    ]
    assert len(terminal_receipts) == 1
    # Terminal receipts are text transcripts, not JSON {"ok": true} payloads.
    # This command has no stdout, so the durable result handle is the evidence
    # that the empty terminal receipt was preserved for the resumed model call.
    assert "[result_id=tr_" in terminal_receipts[0]["content"]


def test_unsupported_checkpoint_version_is_rejected_without_migration(monkeypatch):
    checkpoint = {
        "version": 1,
        "round": 0,
        "messages": [
            {"role": "user", "content": "Создай файл"},
            {"role": "assistant", "content": "", "tool_calls": [{
                "function": {"name": "retired_write_file", "arguments": {"path": "result.txt"}}
            }]},
        ],
    }
    task = {
        "id": "task-old-format",
        "conversation_id": "conversation-1",
        "user_message": "Создай файл",
        "checkpoint_json": json.dumps(checkpoint),
    }
    updates = []
    dispatched = []
    chat_calls = []
    monkeypatch.setattr(core.db, "get_task", lambda task_id: task)
    monkeypatch.setattr(core.db, "update_task", lambda task_id, **fields: updates.append(fields))
    # Verify checkpoint rejection without writing to real SQLite using synthetic IDs.
    monkeypatch.setattr(core.db, "add_message", lambda *args, **kwargs: None)
    monkeypatch.setattr(core, "dispatch_tool", lambda name, args: dispatched.append((name, args)))

    class FakeClient:
        def chat(self, messages, tools):
            chat_calls.append(messages)
            return {"message": {"role": "assistant", "content": "Не должно запускаться"}}

    monkeypatch.setattr(core, "client", FakeClient())
    make_agent()._run_task(task["id"], core.TaskControl())

    assert dispatched == []
    assert chat_calls == []
    assert any(update.get("status") == "failed" for update in updates)
    assert any("Старые состояния не мигрируются" in update.get("error", "") for update in updates)


def test_checkpoint_resume_does_not_duplicate_user_message(monkeypatch):
    checkpoint = {
        "version": 4,
        "execution_mode": "simple",
        "round": 0,
        "phase": "loop",
        "messages": [
            {"role": "system", "content": "system"},
            {"role": "user", "content": "Продолжи"},
        ],
        "pending_calls": [],
        "next_tool_index": 0,
    }
    task = {
        "id": "33333333-3333-4333-8333-333333333333",
        "conversation_id": "conversation-1",
        "user_message": "Продолжи",
        "checkpoint_json": json.dumps(checkpoint),
    }
    updates = []
    history = [{"role": "user", "content": "Продолжи"}]

    monkeypatch.setattr(core.db, "get_task", lambda task_id: task)
    monkeypatch.setattr(
        core.db, "update_task",
        lambda task_id, **fields: updates.append(fields),
    )
    monkeypatch.setattr(
        core.db, "get_messages",
        lambda cid, limit=100: history[-limit:],
    )
    monkeypatch.setattr(
        core.db, "add_message",
        lambda cid, role, content: history.append(
            {"role": role, "content": content}
        ),
    )

    class FakeClient:
        def chat(self, messages, tools):
            return {
                "message": {
                    "role": "assistant",
                    "content": "Готово.",
                }
            }

    monkeypatch.setattr(core, "client", FakeClient())
    monkeypatch.setattr(
        core, "settings",
        SimpleNamespace(max_tool_rounds=3, auto_resume_tasks=False, ollama_context_fallback=32768, workspace_path=Path.cwd() / "workspace"),
    )

    agent = make_agent()
    agent._run_task(task["id"], core.TaskControl())

    assert sum(m["role"] == "user" for m in history) == 1
    assert any(u.get("status") == "completed" for u in updates), updates


def test_journal_running_operation_is_not_repeated(monkeypatch):
    checkpoint = {
        "version": 4,
        "round": 0,
        "phase": "tool_running",
        "messages": [{"role": "user", "content": "Создай файл"}],
        "pending_calls": [{
            "name": "terminal",
            "arguments": {"command": "printf test > result.txt"},
        }],
        "next_tool_index": 0,
        "current_tool": {
            "index": 0,
            "name": "terminal",
            "arguments": {"command": "printf test > result.txt"},
            "operation_id": "op-running-test",
        },
    }
    task = {
        "id": "task-journal-running",
        "conversation_id": "conversation-1",
        "user_message": "Создай файл",
        "checkpoint_json": json.dumps(checkpoint),
    }
    updates = []
    dispatched = []

    monkeypatch.setattr(core.db, "get_task", lambda task_id: task)
    monkeypatch.setattr(
        core.db,
        "update_task",
        lambda task_id, **fields: updates.append(fields),
    )
    monkeypatch.setattr(
        core.db,
        "get_tool_operation",
        lambda operation_id: {
            "operation_id": operation_id,
            "task_id": task["id"],
            "tool_name": "terminal",
            "status": "running",
            "result_json": None,
        },
    )
    monkeypatch.setattr(
        core,
        "dispatch_tool",
        lambda name, args: dispatched.append((name, args)),
    )

    make_agent()._run_task(task["id"], core.TaskControl())

    assert dispatched == []
    assert any(u.get("status") == "interrupted" for u in updates)



@pytest.mark.parametrize(
    ("operation_change", "current_change", "checkpoint_change", "expected_error"),
    [
        ({"task_id": "another-task"}, {}, {}, "другой задаче"),
        ({"tool_name": "read_file"}, {}, {}, "(?i)имя инструмента"),
        ({}, {"arguments": {"command": "printf wrong"}}, {}, "pending call"),
        ({"arguments_json": json.dumps({"command": "printf wrong"})}, {}, {}, "Аргументы операции"),
        ({}, {}, {"next_tool_index": 1}, "next_tool_index"),
    ],
)
def test_completed_journal_receipt_rejects_mismatched_binding(
    operation_change, current_change, checkpoint_change, expected_error
):
    arguments = {"command": "printf test > result.txt"}
    current_tool = {
        "operation_id": "op-binding-test",
        "index": 0,
        "name": "terminal",
        "arguments": arguments,
    }
    checkpoint = {
        "next_tool_index": 0,
        "pending_calls": [{"name": "terminal", "arguments": arguments}],
    }
    checkpoint.update(checkpoint_change)
    current_tool.update(current_change)
    operation = {
        "operation_id": "op-binding-test",
        "task_id": "task-expected",
        "tool_name": "terminal",
        "arguments_json": json.dumps(arguments),
        "status": "completed",
        "result_json": json.dumps({"exit_code": 0}),
    }
    operation.update(operation_change)

    with pytest.raises(ValueError, match=expected_error):
        core._validate_tool_operation_binding(
            operation, current_tool, checkpoint, "task-expected"
        )


def test_completed_journal_receipt_accepts_exact_checkpoint_binding():
    arguments = {"command": "printf test > result.txt"}
    current_tool = {
        "operation_id": "op-binding-valid",
        "index": 0,
        "name": "terminal",
        "arguments": arguments,
    }
    checkpoint = {
        "next_tool_index": 0,
        "pending_calls": [{"name": "terminal", "arguments": arguments}],
    }
    operation = {
        "operation_id": "op-binding-valid",
        "task_id": "task-expected",
        "tool_name": "terminal",
        "arguments_json": json.dumps(arguments),
        "status": "completed",
        "result_json": json.dumps({"exit_code": 0}),
    }

    assert core._validate_tool_operation_binding(
        operation, current_tool, checkpoint, "task-expected"
    ) == (0, "terminal", arguments)



def test_completed_journal_binding_validates_hashed_bulky_arguments():
    arguments = {"rows": [{"sku": "A-100", "quantity": 3}]}
    current_tool = {
        "operation_id": "op-bulky-binding",
        "index": 0,
        "name": "write_spreadsheet",
        "arguments": arguments,
    }
    checkpoint = {
        "next_tool_index": 0,
        "pending_calls": [{"name": "write_spreadsheet", "arguments": arguments}],
    }
    operation = {
        "operation_id": "op-bulky-binding",
        "task_id": "task-expected",
        "tool_name": "write_spreadsheet",
        "arguments_json": core.db._tool_arguments_summary(arguments),
        "status": "completed",
        "result_json": json.dumps({"ok": True}),
    }

    assert core._validate_tool_operation_binding(
        operation, current_tool, checkpoint, "task-expected"
    ) == (0, "write_spreadsheet", arguments)

    tampered_arguments = {"rows": [{"sku": "A-100", "quantity": 4}]}
    current_tool["arguments"] = tampered_arguments
    checkpoint["pending_calls"][0]["arguments"] = tampered_arguments
    with pytest.raises(ValueError, match="Аргументы операции"):
        core._validate_tool_operation_binding(
            operation, current_tool, checkpoint, "task-expected"
        )


def test_completed_journal_operation_resumes_without_dispatch(monkeypatch):
    expected_result = {
        "command": "printf test > result.txt",
        "exit_code": 0,
        "timed_out": False,
    }
    checkpoint = {
        "version": 4,
        "execution_mode": "simple",
        "round": 0,
        "phase": "tool_running",
        "messages": [
            {"role": "system", "content": "system"},
            {"role": "user", "content": "Создай файл"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "function": {
                        "name": "terminal",
                        "arguments": {
                            "command": "printf test > result.txt",
                        },
                    }
                }],
            },
        ],
        "pending_calls": [{
            "name": "terminal",
            "arguments": {"command": "printf test > result.txt"},
        }],
        "next_tool_index": 0,
        "current_tool": {
            "index": 0,
            "name": "terminal",
            "arguments": {"command": "printf test > result.txt"},
            "operation_id": "op-completed-test",
        },
    }
    task = {
        "id": "44444444-4444-4444-8444-444444444444",
        "conversation_id": "conversation-1",
        "user_message": "Создай файл",
        "checkpoint_json": json.dumps(checkpoint),
    }
    updates = []
    dispatched = []
    chat_messages = []
    history = [{"role": "user", "content": "Создай файл"}]

    monkeypatch.setattr(
        core.db,
        "add_message",
        lambda cid, role, content: history.append({
            "role": role,
            "content": content,
        }),
    )
    monkeypatch.setattr(
        core.db,
        "get_messages",
        lambda cid, limit=100: history[-limit:],
    )

    monkeypatch.setattr(core.db, "get_task", lambda task_id: task)
    monkeypatch.setattr(
        core.db,
        "update_task",
        lambda task_id, **fields: updates.append(fields),
    )
    monkeypatch.setattr(
        core.db,
        "get_tool_operation",
        lambda operation_id: {
            "operation_id": operation_id,
            "task_id": task["id"],
            "tool_name": "terminal",
            "arguments_json": json.dumps({"command": "printf test > result.txt"}),
            "status": "completed",
            "result_json": json.dumps(expected_result),
        },
    )
    monkeypatch.setattr(
        core,
        "dispatch_tool",
        lambda name, args: dispatched.append((name, args)),
    )

    class FakeClient:
        def chat(self, messages, tools):
            chat_messages.append(messages)
            return {
                "message": {
                    "role": "assistant",
                    "content": "Файл создан.",
                }
            }

    monkeypatch.setattr(core, "client", FakeClient())
    monkeypatch.setattr(
        core,
        "settings",
        SimpleNamespace(max_tool_rounds=3, auto_resume_tasks=False, ollama_context_fallback=32768, workspace_path=Path.cwd() / "workspace"),
    )

    make_agent()._run_task(task["id"], core.TaskControl())

    assert dispatched == []
    assert chat_messages, f"Агент должен продолжить работу после восстановления; updates={updates}"
    restored_messages = [
        message for message in chat_messages[0]
        if message.get("role") == "tool"
        and message.get("tool_name") == "terminal"
    ]
    assert len(restored_messages) == 1
    restored_content = json.loads(restored_messages[0]["content"])
    assert restored_content == {"ok": True, "result": expected_result}
    assert not any(
        update.get("status") == "interrupted"
        for update in updates
    )


def test_receipt_failure_does_not_advance_checkpoint_or_repeat_tool(monkeypatch):
    checkpoint = {
        "version": 4,
        "execution_mode": "simple",
        "round": 0,
        "phase": "tools_pending",
        "messages": [
            {"role": "system", "content": "system"},
            {"role": "user", "content": "Создай файл"},
        ],
        "pending_calls": [{
            "name": "terminal",
            "arguments": {"command": "printf test > result.txt"},
        }],
        "next_tool_index": 0,
    }
    task = {
        "id": "55555555-5555-4555-8555-555555555555",
        "conversation_id": "conversation-1",
        "user_message": "Создай файл",
        "checkpoint_json": json.dumps(checkpoint),
    }
    updates = []
    dispatched = []
    messages = []

    monkeypatch.setattr(core.db, "get_task", lambda task_id: task)
    monkeypatch.setattr(
        core.db,
        "update_task",
        lambda task_id, **fields: updates.append(fields),
    )
    monkeypatch.setattr(
        core.db,
        "create_tool_operation",
        lambda **kwargs: {
            "operation_id": kwargs["operation_id"],
            "task_id": kwargs["task_id"],
            "tool_name": kwargs["tool_name"],
            "status": "running",
            "result_json": None,
        },
    )

    def dispatch(name, args, **kwargs):
        # Match the current sandbox dispatch contract.
        dispatched.append((name, args))
        return {
            "command": args["command"],
            "exit_code": 0,
            "timed_out": False,
        }

    monkeypatch.setattr(core, "dispatch_tool", dispatch)

    def fail_receipt(operation_id, result):
        raise OSError("simulated receipt write failure")

    monkeypatch.setattr(core.db, "complete_tool_operation", fail_receipt)
    monkeypatch.setattr(
        core.db,
        "add_message",
        lambda cid, role, content: messages.append({
            "role": role,
            "content": content,
        }),
    )

    make_agent()._run_task(task["id"], core.TaskControl())

    assert len(dispatched) == 1
    assert dispatched[0][0] == "terminal"
    assert dispatched[0][1]["command"] == "printf test > result.txt"
    assert any(
        update.get("status") == "interrupted"
        and "simulated receipt write failure" in update.get("error", "")
        for update in updates
    )

    saved_checkpoints = [
        json.loads(update["checkpoint_json"])
        for update in updates
        if "checkpoint_json" in update
    ]
    assert saved_checkpoints
    last_checkpoint = saved_checkpoints[-1]
    assert last_checkpoint["phase"] == "tool_running"
    assert last_checkpoint["current_tool"]["name"] == "terminal"
    assert not any(
        message.get("role") == "tool"
        and message.get("tool_name") == "terminal"
        for message in last_checkpoint["messages"]
    )


def test_failed_task_can_resume_from_saved_checkpoint(monkeypatch):
    checkpoint = {
        "version": 4,
        "execution_mode": "simple",
        "phase": "loop",
        "messages": [{"role": "user", "content": "Продолжи работу"}],
        "pending_calls": [],
        "next_tool_index": 0,
        "provider": "ollama",
        "model": "qwen3.5:9b",
    }
    task = {
        "id": "task-failed-resume",
        "conversation_id": "conversation-1",
        "status": "failed",
        "error": "RuntimeError: temporary provider error",
        "checkpoint_json": json.dumps(checkpoint),
    }
    updates = []
    started = []

    monkeypatch.setattr(core.db, "get_task", lambda task_id: task)
    def update_task(task_id, **fields):
        updates.append(fields)
        task.update(fields)
    monkeypatch.setattr(core.db, "update_task", update_task)

    class FakeThread:
        def __init__(self, *, target, args, daemon):
            self.target = target
            self.args = args
            self.daemon = daemon
        def start(self):
            started.append(self)

    monkeypatch.setattr(core.threading, "Thread", FakeThread)
    agent = make_agent()

    resumed = agent.resume(task["id"])

    assert resumed["status"] == "queued"
    assert resumed["error"] is None
    assert json.loads(resumed["checkpoint_json"]) == checkpoint
    assert len(started) == 1
    assert started[0].args[0] == task["id"]
    assert isinstance(started[0].args[1], core.TaskControl)



def test_resume_stage_revision_rolls_back_before_its_accepted_commit(monkeypatch):
    from agent.sandbox_manager import sandbox_manager

    captured = []
    monkeypatch.setattr(core, "_task_project_root", lambda task_id: "/task/project")
    monkeypatch.setattr(
        sandbox_manager,
        "execute",
        lambda conversation_id, command, **kwargs: captured.append(command) or {
            "exit_code": 0, "stdout": "", "stderr": "",
        },
    )

    core._git_task_checkpoint(
        "conversation", "task", "Resume rollback before stage_2",
        rollback=True, rollback_before_stage_id="stage_2",
    )

    command = captured[0]
    assert "Accepted stage stage_2:" in command
    assert 'reset --hard "$accepted_commit^"' in command
    assert 'git -C /task/project clean -fd -- .' in command


def test_resume_continues_current_stage_without_re_reviewing_accepted_stages(monkeypatch):
    stage_context = {
        "context_package": "Accepted interfaces from earlier stages.",
        "stage": "Implement the current subsystem",
        "expected_result": "The current subsystem is implemented",
        "stage_instruction": "Continue implementation from the saved stage context.",
    }
    plan = {
        "version": 2,
        "goal": "PRIVATE-OVERALL-GOAL-SENTINEL",
        "status": "in_progress",
        "current_step_id": "step_3",
        "steps": [
            {
                "id": "step_1", "description": "Accepted foundation",
                "expected_result": "Foundation exists", "task_prompt": "Already accepted.",
                "dependencies": [], "status": "completed", "review_reason": "Accepted.",
            },
            {
                "id": "step_2", "description": "Accepted subsystem",
                "expected_result": "Subsystem exists", "task_prompt": "Already accepted.",
                "dependencies": [], "status": "completed", "review_reason": "Accepted.",
            },
            {
                "id": "step_3", "description": "Implement the current subsystem",
                "expected_result": "The current subsystem is implemented",
                "task_prompt": "Continue implementation from the saved stage context.",
                "dependencies": [], "status": "in_progress", "review_reason": None,
            },
        ],
    }
    checkpoint = {
        "version": 4,
        "execution_mode": "planned",
        "round": 0,
        "phase": "loop",
        "messages": [
            {"role": "system", "content": "system"},
            {"role": "user", "content": json.dumps(stage_context)},
        ],
        "pending_calls": [],
        "next_tool_index": 0,
        "plan": plan,
        "executor_stage_id": "step_3",
        "executor_context_id": "saved-step-3-context",
        "review_step_results": True,
        "prepare_step_prompts": False,
        "step_attempts": {},
        "step_tool_failures": {},
        "step_tool_evidence": {},
        "tool_result_archive": {},
        "raw_tool_result_archive": {},
        "event_archive": [],
        "provider": "ollama",
        "model": "qwen3.5:9b",
    }
    task = {
        "id": "66666666-6666-4666-8666-666666666666",
        "conversation_id": "conversation-resume-stage",
        "user_message": "PRIVATE-OVERALL-GOAL-SENTINEL",
        "checkpoint_json": json.dumps(checkpoint),
    }
    updates = []
    history = [{"role": "user", "content": task["user_message"]}]
    chat_messages = []
    reviewed_steps = []

    monkeypatch.setattr(core.db, "get_task", lambda task_id: task)

    def update_task(task_id, **fields):
        updates.append(fields)
        task.update(fields)

    monkeypatch.setattr(core.db, "update_task", update_task)
    monkeypatch.setattr(core.db, "get_messages", lambda cid, limit=100: history[-limit:])
    monkeypatch.setattr(
        core.db, "add_message",
        lambda cid, role, content: history.append({"role": role, "content": content}),
    )
    monkeypatch.setattr(core.db, "acknowledge_checkpointed_tool_operations", lambda task_id: None)
    monkeypatch.setattr(core.db, "record_debug_trace", lambda *args, **kwargs: None)
    monkeypatch.setattr(core, "_git_task_checkpoint", lambda *args, **kwargs: {"ok": True})

    def review(plan_arg, step, report, **kwargs):
        reviewed_steps.append(step["id"])
        return {"decision": "complete_step", "reason": "Current stage accepted."}

    monkeypatch.setattr(core, "_review_step", review)

    class FakeClient:
        def chat(self, messages, tools):
            chat_messages.append(messages)
            return {"message": {"role": "assistant", "content": "Current stage report."}}

    monkeypatch.setattr(core, "client", FakeClient())
    monkeypatch.setattr(
        core, "settings",
        SimpleNamespace(
            max_tool_rounds=3, auto_resume_tasks=False,
            ollama_context_fallback=32768, workspace_path=Path.cwd() / "workspace",
        ),
    )

    make_agent()._run_task(task["id"], core.TaskControl())

    assert reviewed_steps == ["step_3"]
    assert len(chat_messages) == 1
    serialized = json.dumps(chat_messages[0], ensure_ascii=False)
    assert "PRIVATE-OVERALL-GOAL-SENTINEL" not in serialized
    assert "Accepted interfaces from earlier stages." in serialized
    assert any(update.get("status") == "completed" for update in updates)


def test_resume_continues_current_stage_without_re_reviewing_accepted_stages(monkeypatch):
    stage_context = {
        "context_package": "Accepted interfaces from earlier stages.",
        "stage": "Implement the current subsystem",
        "expected_result": "The current subsystem is implemented",
        "stage_instruction": "Continue implementation from the saved stage context.",
    }
    plan = {
        "version": 2,
        "goal": "PRIVATE-OVERALL-GOAL-SENTINEL",
        "status": "in_progress",
        "current_step_id": "step_3",
        "steps": [
            {
                "id": "step_1", "description": "Accepted foundation",
                "expected_result": "Foundation exists", "task_prompt": "Already accepted.",
                "dependencies": [], "status": "completed", "review_reason": "Accepted.",
            },
            {
                "id": "step_2", "description": "Accepted subsystem",
                "expected_result": "Subsystem exists", "task_prompt": "Already accepted.",
                "dependencies": [], "status": "completed", "review_reason": "Accepted.",
            },
            {
                "id": "step_3", "description": "Implement the current subsystem",
                "expected_result": "The current subsystem is implemented",
                "task_prompt": "Continue implementation from the saved stage context.",
                "dependencies": [], "status": "in_progress", "review_reason": None,
            },
        ],
    }
    checkpoint = {
        "version": 4,
        "execution_mode": "planned",
        "round": 0,
        "phase": "loop",
        "messages": [
            {"role": "system", "content": "system"},
            {"role": "user", "content": json.dumps(stage_context)},
        ],
        "pending_calls": [],
        "next_tool_index": 0,
        "plan": plan,
        "executor_stage_id": "step_3",
        "executor_context_id": "saved-step-3-context",
        "review_step_results": True,
        "prepare_step_prompts": False,
        "step_attempts": {},
        "step_tool_failures": {},
        "step_tool_evidence": {},
        "tool_result_archive": {},
        "raw_tool_result_archive": {},
        "event_archive": [],
        "provider": "ollama",
        "model": "qwen3.5:9b",
    }
    task = {
        "id": "66666666-6666-4666-8666-666666666666",
        "conversation_id": "conversation-resume-stage",
        "user_message": "PRIVATE-OVERALL-GOAL-SENTINEL",
        "checkpoint_json": json.dumps(checkpoint),
    }
    updates = []
    history = [{"role": "user", "content": task["user_message"]}]
    chat_messages = []
    reviewed_steps = []

    monkeypatch.setattr(core.db, "get_task", lambda task_id: task)

    def update_task(task_id, **fields):
        updates.append(fields)
        task.update(fields)

    monkeypatch.setattr(core.db, "update_task", update_task)
    monkeypatch.setattr(core.db, "get_messages", lambda cid, limit=100: history[-limit:])
    monkeypatch.setattr(
        core.db, "add_message",
        lambda cid, role, content: history.append({"role": role, "content": content}),
    )
    monkeypatch.setattr(core.db, "acknowledge_checkpointed_tool_operations", lambda task_id: None)
    monkeypatch.setattr(core.db, "record_debug_trace", lambda *args, **kwargs: None)
    monkeypatch.setattr(core, "_git_task_checkpoint", lambda *args, **kwargs: {"ok": True})

    def review(plan_arg, step, report, **kwargs):
        reviewed_steps.append(step["id"])
        return {"decision": "complete_step", "reason": "Current stage accepted."}

    monkeypatch.setattr(core, "_review_step", review)

    class FakeClient:
        def chat(self, messages, tools):
            chat_messages.append(messages)
            return {"message": {"role": "assistant", "content": "Current stage report."}}

    monkeypatch.setattr(core, "client", FakeClient())
    monkeypatch.setattr(
        core, "settings",
        SimpleNamespace(
            max_tool_rounds=3, auto_resume_tasks=False,
            ollama_context_fallback=32768, workspace_path=Path.cwd() / "workspace",
        ),
    )

    make_agent()._run_task(task["id"], core.TaskControl())

    assert reviewed_steps == ["step_3"]
    assert len(chat_messages) == 1
    serialized = json.dumps(chat_messages[0], ensure_ascii=False)
    assert "PRIVATE-OVERALL-GOAL-SENTINEL" not in serialized
    assert "Accepted interfaces from earlier stages." in serialized
    assert any(update.get("status") == "completed" for update in updates)
