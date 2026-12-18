import json
from pathlib import Path
from types import SimpleNamespace

import agent.core as core


def test_sqlite_checkpoint_survives_agent_restart_without_replaying_tool(
    tmp_path, monkeypatch
):
    # Изолируем базу от рабочих данных приложения.
    database_path = tmp_path / "integration.sqlite3"

    monkeypatch.setattr(
        core.db,
        "settings",
        SimpleNamespace(database_path=database_path),
    )
    monkeypatch.setattr(
        core,
        "settings",
        SimpleNamespace(max_tool_rounds=3, auto_resume_tasks=False, ollama_context_fallback=32768, workspace_path=tmp_path / "workspace"),
    )

    # Настоящая SQLite: схема, соединения и CRUD-функции проекта.
    core.db.init_db()
    conversation = core.db.create_conversation("Integration test")
    task = core.db.create_task(
        conversation["id"],
        "Создай тестовый файл",
    )

    # Имитируем сохранённое состояние процесса, прерванного во время инструмента.
    checkpoint = {
        "version": 4,
        "round": 0,
        "phase": "tool_running",
        "messages": [
            {"role": "system", "content": "test"},
            {"role": "user", "content": "Создай тестовый файл"},
        ],
        "pending_calls": [
            {
                "name": "terminal",
                "arguments": {
                    "command": "printf test > result.txt",
                },
            }
        ],
        "next_tool_index": 0,
        "current_tool": {
            "index": 0,
            "name": "terminal",
            "arguments": {
                "command": "printf test > result.txt",
            },
        },
    }

    core.db.update_task(
        task["id"],
        checkpoint_json=json.dumps(checkpoint, ensure_ascii=False),
        status="running",
    )

    # Проверяем сохранность после повторного чтения из SQLite.
    saved_task = core.db.get_task(task["id"])
    saved_checkpoint = json.loads(saved_task["checkpoint_json"])

    assert saved_checkpoint["phase"] == "tool_running"
    assert saved_checkpoint["current_tool"]["name"] == "terminal"

    # Новый экземпляр агента имитирует восстановление после перезапуска.
    dispatched = []
    monkeypatch.setattr(
        core,
        "dispatch_tool",
        lambda name, args: dispatched.append((name, args)),
    )

    agent = core.Agent()
    agent._run_task(task["id"], core.TaskControl())

    recovered_task = core.db.get_task(task["id"])

    assert dispatched == []
    assert recovered_task["status"] == "interrupted"
    assert "Повторный запуск запрещён" in recovered_task["error"]

    # Проверяем, что исходная контрольная точка осталась в базе.
    final_checkpoint = json.loads(recovered_task["checkpoint_json"])
    assert final_checkpoint["phase"] == "tool_running"
    assert final_checkpoint["current_tool"]["name"] == "terminal"


def test_sqlite_resume_uses_saved_tool_result_without_reexecution(
    tmp_path, monkeypatch
):
    import threading

    database_path = tmp_path / "resume.sqlite3"

    monkeypatch.setattr(
        core.db,
        "settings",
        SimpleNamespace(database_path=database_path),
    )
    monkeypatch.setattr(
        core,
        "settings",
        SimpleNamespace(max_tool_rounds=3, auto_resume_tasks=False, ollama_context_fallback=32768, workspace_path=tmp_path / "workspace"),
    )

    core.db.init_db()
    conversation = core.db.create_conversation("Resume integration test")
    task = core.db.create_task(
        conversation["id"],
        "Создай тестовый файл",
    )

    # Моделируем инструмент, который уже выполнился.
    # Его результат и сообщение tool записаны в контрольную точку.
    tool_result = {
        "ok": True,
        "result": {"command": "printf test > result.txt", "exit_code": 0, "timed_out": False},
    }
    checkpoint = {
        "version": 4,
        "execution_mode": "simple",
        "round": 0,
        "phase": "tools_pending",
        "messages": [
            {"role": "system", "content": "test"},
            {"role": "user", "content": "Создай тестовый файл"},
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
            {
                "role": "tool",
                "tool_name": "terminal",
                "content": json.dumps(tool_result, ensure_ascii=False),
            },
        ],
        "pending_calls": [
            {
                "name": "terminal",
                "arguments": {
                    "command": "printf test > result.txt",
                },
            }
        ],
        "next_tool_index": 1,
    }

    core.db.update_task(
        task["id"],
        checkpoint_json=json.dumps(checkpoint, ensure_ascii=False),
        status="interrupted",
    )

    # Если инструмент будет вызван повторно, тест это обнаружит.
    dispatched = []

    def forbidden_dispatch(name, args):
        dispatched.append((name, args))
        raise AssertionError("Инструмент нельзя выполнять повторно")

    monkeypatch.setattr(core, "dispatch_tool", forbidden_dispatch)

    # Модель получает сохранённый результат и возвращает финальный ответ.
    chat_inputs = []

    class FakeClient:
        def chat(self, messages, tools):
            chat_inputs.append(messages)
            assert any(
                message.get("role") == "tool"
                and message.get("tool_name") == "terminal"
                and json.loads(message.get("content") or "") == tool_result
                for message in messages
            ), messages
            return {
                "message": {
                    "role": "assistant",
                    "content": "Файл создан ранее.",
                }
            }

    monkeypatch.setattr(core, "client", FakeClient())

    agent = core.Agent.__new__(core.Agent)
    agent.controls = {}
    agent.threads = {}
    agent._lock = threading.RLock()

    agent._run_task(task["id"], core.TaskControl())

    recovered_task = core.db.get_task(task["id"])

    assert dispatched == []
    assert len(chat_inputs) == 1
    assert recovered_task["status"] == "completed", recovered_task.get("error")
    assert recovered_task["result"] == "Файл создан ранее."
    assert json.loads(recovered_task["checkpoint_json"])["phase"] == "completed"


def test_checkpoint_survives_separate_python_processes(tmp_path):
    import os
    import subprocess
    import sys

    database_path = tmp_path / "process_restart.sqlite3"
    workspace_path = tmp_path / "workspace"

    env = os.environ.copy()
    env["DATABASE_PATH"] = str(database_path)
    env["WORKSPACE_PATH"] = str(workspace_path)
    env["AUTO_RESUME_TASKS"] = "false"
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [os.environ.get("PYTHONPATH", ""), str(Path(__file__).resolve().parents[1])]))

    # Первый процесс создаёт задачу и сохраняет состояние перед инструментом.
    create_script = r'''
import json
from agent import db

db.init_db()
conversation = db.create_conversation("Process restart test")
task = db.create_task(conversation["id"], "Создай тестовый файл")

checkpoint = {
    "version": 4,
    "round": 0,
    "phase": "tool_running",
    "messages": [
        {"role": "system", "content": "test"},
        {"role": "user", "content": "Создай тестовый файл"}
    ],
    "pending_calls": [{
        "name": "terminal",
        "arguments": {"command": "printf test > result.txt"}
    }],
    "next_tool_index": 0,
    "current_tool": {
        "index": 0,
        "name": "terminal",
        "arguments": {"command": "printf test > result.txt"}
    }
}

db.update_task(
    task["id"],
    status="running",
    checkpoint_json=json.dumps(checkpoint, ensure_ascii=False),
)
print(task["id"])
'''

    first = subprocess.run(
        [sys.executable, "-c", create_script],
        env=env,
        cwd=Path(__file__).resolve().parents[1],
        text=True,
        capture_output=True,
        timeout=30,
    )
    assert first.returncode == 0, (
        f"Первый процесс завершился с ошибкой:\n{first.stdout}\n{first.stderr}"
    )

    task_id = first.stdout.strip().splitlines()[-1]
    assert task_id

    # Второй, независимый процесс открывает ту же базу и восстанавливает задачу.
    recover_script = r'''
import json
import sys
from agent import db
import agent.core as core

task_id = sys.argv[1]
db.init_db()

task = db.get_task(task_id)
assert task is not None, "Задача не найдена после перезапуска процесса"

checkpoint = json.loads(task["checkpoint_json"])
assert checkpoint["phase"] == "tool_running"

calls = []
core.dispatch_tool = lambda name, args: calls.append((name, args))

agent = core.Agent()
agent._run_task(task_id, core.TaskControl())

recovered = db.get_task(task_id)

assert calls == [], f"Инструмент был повторно вызван: {calls}"
assert recovered["status"] == "interrupted", recovered
assert "Повторный запуск запрещён" in recovered["error"], recovered
assert json.loads(recovered["checkpoint_json"])["phase"] == "tool_running"

print("PROCESS_RESTART_RECOVERY_OK")
'''

    second = subprocess.run(
        [sys.executable, "-c", recover_script, task_id],
        env=env,
        cwd=Path(__file__).resolve().parents[1],
        text=True,
        capture_output=True,
        timeout=30,
    )
    assert second.returncode == 0, (
        f"Второй процесс завершился с ошибкой:\n{second.stdout}\n{second.stderr}"
    )
    assert "PROCESS_RESTART_RECOVERY_OK" in second.stdout


def test_tool_running_recovers_completed_terminal_from_journal(tmp_path, monkeypatch):
    """Recover a completed terminal operation without replaying the command."""
    import json
    import threading
    import uuid
    from types import SimpleNamespace
    from agent import tools as agent_tools
    from agent.sandbox_manager import sandbox_manager

    database_path = tmp_path / "crash_boundary.sqlite3"
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.setattr(core.db, "settings", SimpleNamespace(database_path=database_path))
    monkeypatch.setattr(core, "settings", SimpleNamespace(
        max_tool_rounds=3, auto_resume_tasks=False,
        workspace_path=workspace.resolve(), ollama_context_fallback=32768,
    ))
    monkeypatch.setattr(agent_tools, "settings", SimpleNamespace(workspace_path=workspace.resolve()))

    core.db.init_db()
    conversation = core.db.create_conversation("Crash boundary test")
    task = core.db.create_task(conversation["id"], "Создай result.txt")
    operation_id = str(uuid.uuid4())
    arguments = {"command": "printf 'durable result' > result.txt"}
    actual_result = {"command": arguments["command"], "exit_code": 0, "timed_out": False}
    monkeypatch.setattr(sandbox_manager, "terminal_command", lambda *args, **kwargs: dict(actual_result))

    core.db.create_tool_operation(operation_id, task["id"], "terminal", arguments)
    dispatched_result = agent_tools.dispatch_tool(
        "terminal", arguments, task_id=task["id"], conversation_id=conversation["id"],
        idempotency_key=operation_id,
    )
    assert dispatched_result == actual_result
    core.db.complete_tool_operation(operation_id, dispatched_result)
    assert core.db.get_tool_operation(operation_id)["status"] == "completed"

    checkpoint = {
        "version": 4,
        "execution_mode": "simple",
        "round": 0,
        "phase": "tool_running",
        "messages": [
            {"role": "system", "content": "test"},
            {"role": "user", "content": "Создай result.txt"},
            {"role": "assistant", "content": "", "tool_calls": [{
                "function": {"name": "terminal", "arguments": arguments}
            }],
            },
        ],
        "pending_calls": [{"name": "terminal", "arguments": arguments}],
        "next_tool_index": 0,
        "current_tool": {"name": "terminal", "index": 0, "arguments": arguments, "operation_id": operation_id},
    }
    core.db.update_task(
        task["id"], checkpoint_json=json.dumps(checkpoint, ensure_ascii=False),
        status="interrupted",
    )

    dispatched = []
    def forbidden_dispatch(name, args):
        dispatched.append((name, args))
        raise AssertionError("terminal нельзя выполнять повторно")
    monkeypatch.setattr(core, "dispatch_tool", forbidden_dispatch)

    chat_inputs = []
    class FakeClient:
        def chat(self, messages, tools):
            chat_inputs.append(messages)
            recovered = [
                message for message in messages
                if message.get("role") == "tool" and message.get("tool_name") == "terminal"
            ]
            assert len(recovered) == 1, messages
            assert json.loads(recovered[0]["content"]) == {"ok": True, "result": actual_result}
            return {"message": {"role": "assistant", "content": "Команда восстановлена из журнала."}}

    monkeypatch.setattr(core, "client", FakeClient())
    agent = core.Agent.__new__(core.Agent)
    agent.controls = {}
    agent.threads = {}
    agent._lock = threading.RLock()
    agent._run_task(task["id"], core.TaskControl())

    recovered_task = core.db.get_task(task["id"])
    final_checkpoint = json.loads(recovered_task["checkpoint_json"])
    assert dispatched == []
    assert len(chat_inputs) == 1
    assert recovered_task["status"] == "completed"
    assert recovered_task["result"] == "Команда восстановлена из журнала."
    assert final_checkpoint["phase"] == "completed"
    assert "current_tool" not in final_checkpoint
    # The durable checkpoint now owns the receipt; SQLite keeps journal
    # metadata but no longer needs a second full result payload.
    journal_row = core.db.get_tool_operation(operation_id)
    assert journal_row["status"] == "completed"
    assert journal_row["result_json"] is None



def test_journal_result_is_released_only_after_checkpoint_ack(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from agent import db

    database_path = tmp_path / "journal_retention.sqlite3"
    monkeypatch.setattr(db, "settings", SimpleNamespace(database_path=database_path))
    db.init_db()
    conversation = db.create_conversation("Journal retention")
    task = db.create_task(conversation["id"], "Сохрани результат")
    operation_id = "operation-retention-test"
    arguments = {"command": "printf durable"}
    result = {"exit_code": 0, "stdout": "durable"}

    db.create_tool_operation(operation_id, task["id"], "terminal", arguments)
    db.complete_tool_operation(operation_id, result)

    before_ack = db.get_tool_operation(operation_id)
    assert before_ack["status"] == "completed"
    assert json.loads(before_ack["result_json"]) == result

    # A journal row cannot be acknowledged until the durable checkpoint
    # actually contains the matching receipt.
    assert db.acknowledge_tool_operation_checkpointed(operation_id, task["id"]) is False
    assert db.get_tool_operation(operation_id)["result_json"] is not None

    checkpoint = {
        "version": 4,
        "phase": "tools_pending",
        "messages": [{
            "role": "tool",
            "tool_name": "terminal",
            "content": json.dumps(result),
            "_event_id": f"tool-operation:{operation_id}",
        }],
    }
    db.update_task(task["id"], checkpoint_json=json.dumps(checkpoint))
    assert db.acknowledge_tool_operation_checkpointed(operation_id, task["id"]) is True
    after_ack = db.get_tool_operation(operation_id)
    assert after_ack["status"] == "completed"
    assert after_ack["result_json"] is None
    assert after_ack["task_id"] == task["id"]
    assert db.acknowledge_tool_operation_checkpointed(operation_id, task["id"]) is False


def test_sqlite_maintenance_reclaims_free_pages_and_truncates_wal(tmp_path, monkeypatch):
    import sqlite3
    from types import SimpleNamespace
    from agent import db

    path = tmp_path / "maintenance.sqlite3"
    monkeypatch.setattr(db, "settings", SimpleNamespace(database_path=path))
    db.init_db()

    con = sqlite3.connect(path)
    con.execute("CREATE TABLE growth_test (payload BLOB)")
    con.execute("INSERT INTO growth_test VALUES (?)", (b"x" * (2 * 1024 * 1024),))
    con.commit()
    con.execute("DELETE FROM growth_test")
    con.commit()
    con.close()

    before = path.stat().st_size
    result = db.maintain_database(
        force_checkpoint=True, vacuum_threshold=0.10, minimum_size_bytes=0
    )
    after = path.stat().st_size

    assert result["vacuum"] == "completed"
    assert after < before
    assert result["free_ratio"] > 0
    with sqlite3.connect(path) as check:
        assert check.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        assert check.execute("SELECT COUNT(*) FROM growth_test").fetchone()[0] == 0



def test_journal_acknowledgement_rejects_checkpoint_with_wrong_receipt_binding(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from agent import db

    database_path = tmp_path / "journal_wrong_ack.sqlite3"
    monkeypatch.setattr(db, "settings", SimpleNamespace(database_path=database_path))
    db.init_db()
    conversation = db.create_conversation("Wrong journal acknowledgement")
    task = db.create_task(conversation["id"], "Сохрани результат")
    operation_id = "operation-wrong-ack"
    result = {"exit_code": 0}
    db.create_tool_operation(operation_id, task["id"], "terminal", {"command": "true"})
    db.complete_tool_operation(operation_id, result)

    checkpoint = {
        "version": 4,
        "phase": "tools_pending",
        "messages": [{
            "role": "tool",
            "tool_name": "read_file",
            "content": "not the terminal receipt",
            "_event_id": f"tool-operation:{operation_id}",
        }],
    }
    db.update_task(task["id"], checkpoint_json=json.dumps(checkpoint))
    assert db.acknowledge_tool_operation_checkpointed(operation_id, task["id"]) is False
    assert db.get_tool_operation(operation_id)["result_json"] is not None



def test_reconcile_clears_only_journal_results_already_in_checkpoint(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from agent import db

    database_path = tmp_path / "journal_reconcile.sqlite3"
    monkeypatch.setattr(db, "settings", SimpleNamespace(database_path=database_path))
    db.init_db()
    conversation = db.create_conversation("Journal reconcile")
    task = db.create_task(conversation["id"], "Сохрани результат")

    checkpointed_id = "operation-already-checkpointed"
    pending_id = "operation-still-running"
    result = {"exit_code": 0}
    db.create_tool_operation(checkpointed_id, task["id"], "terminal", {"command": "true"})
    db.complete_tool_operation(checkpointed_id, result)
    db.create_tool_operation(pending_id, task["id"], "terminal", {"command": "false"})
    db.complete_tool_operation(pending_id, result)

    checkpoint = {
        "version": 4,
        "phase": "tool_running",
        "current_tool": {
            "operation_id": pending_id,
            "name": "terminal",
            "index": 0,
            "arguments": {"command": "false"},
        },
        "messages": [{
            "role": "tool",
            "tool_name": "terminal",
            "content": json.dumps(result),
            "_event_id": f"tool-operation:{checkpointed_id}",
        }],
    }
    db.update_task(task["id"], checkpoint_json=json.dumps(checkpoint))

    assert db.acknowledge_checkpointed_tool_operations(task["id"]) == 1
    assert db.get_tool_operation(checkpointed_id)["result_json"] is None
    assert json.loads(db.get_tool_operation(pending_id)["result_json"]) == result
