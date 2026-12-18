import json
from types import SimpleNamespace

from agent import core, db, web


def setup_db(monkeypatch, tmp_path):
    database_path = tmp_path / "agent.sqlite3"
    workspace_path = tmp_path / "workspace"
    workspace_path.mkdir()
    monkeypatch.setattr(
        db, "settings",
        SimpleNamespace(database_path=database_path, workspace_path=workspace_path),
    )
    db.init_db()
    conversation = db.create_conversation("Terminal operation journal test")
    return db.create_task(conversation["id"], "Run interactive terminal command")


def _receipt(journal_id, remote_id):
    return {
        "role": "tool",
        "tool_name": "terminal",
        "_event_id": f"tool-operation:{journal_id}",
        "content": "Waiting for input",
        "_localagent_internal": {
            "state": "waiting_input",
            "operation_id": remote_id,
            "_terminal_operation_id": remote_id,
            "_terminal_text": "Waiting for input",
        },
    }


def test_waiting_input_keeps_tool_journal_running_after_checkpoint_ack(monkeypatch, tmp_path):
    task = setup_db(monkeypatch, tmp_path)
    journal_id = "terminal-call-1"
    remote_id = "swerex-operation-1"
    db.create_tool_operation(journal_id, task["id"], "terminal", {"command": "npm create vite@latest ."})
    db.save_tool_operation_progress(journal_id, {
        "state": "waiting_input",
        "operation_id": remote_id,
        "_terminal_operation_id": remote_id,
        "_terminal_text": "Package name:",
    })
    checkpoint = {"version": 4, "messages": [_receipt(journal_id, remote_id)]}
    with db.connect() as con:
        con.execute(
            "UPDATE tasks SET checkpoint_json = ? WHERE id = ?",
            (json.dumps(checkpoint), task["id"]),
        )

    assert db.acknowledge_tool_operation_checkpointed(journal_id, task["id"]) is True
    operation = db.get_tool_operation(journal_id)
    assert operation["status"] == "running"
    assert operation["result_json"] is None
    status, detail = web._operation_status(operation, checkpoint)
    assert status == "running"
    assert "ожидает интерактивный ввод" in detail


def test_final_remote_result_completes_all_terminal_calls_for_same_process(monkeypatch, tmp_path):
    task = setup_db(monkeypatch, tmp_path)
    remote_id = "swerex-operation-2"
    for journal_id in ("terminal-call-1", "terminal-call-2", "terminal-call-final"):
        db.create_tool_operation(journal_id, task["id"], "terminal", {"command": "terminal input"})
    messages = [
        _receipt("terminal-call-1", remote_id),
        _receipt("terminal-call-2", remote_id),
    ]

    completed = core._finalize_pending_terminal_tool_operations(
        task["id"],
        messages,
        [],
        remote_id,
        {
            "state": "completed",
            "exit_code": 0,
            "timed_out": False,
            "interrupted": False,
            "duration_seconds": 18.5,
        },
        current_operation_id="terminal-call-final",
    )

    assert set(completed) == {"terminal-call-1", "terminal-call-2"}
    for journal_id in ("terminal-call-1", "terminal-call-2"):
        operation = db.get_tool_operation(journal_id)
        assert operation["status"] == "completed"
        result = json.loads(operation["result_json"])
        assert result["state"] == "completed"
        assert result["exit_code"] == 0
        assert result["_terminal_operation_id"] == remote_id
    assert db.get_tool_operation("terminal-call-final")["status"] == "running"
    # The compact final summary must survive checkpoint acknowledgement so the
    # UI does not mistake the old waiting_input receipt for the final state.
    assert db.acknowledge_tool_operation_checkpointed("terminal-call-1", task["id"]) is False
    retained = db.get_tool_operation("terminal-call-1")
    assert json.loads(retained["result_json"])["state"] == "completed"


def test_out_of_band_cancel_finalizes_waiting_terminal_journal_row(monkeypatch, tmp_path):
    task = setup_db(monkeypatch, tmp_path)
    journal_id = "terminal-call-cancelled"
    remote_id = "swerex-operation-cancelled"
    db.create_tool_operation(journal_id, task["id"], "terminal", {"command": "npx create-vite"})
    db.save_tool_operation_progress(journal_id, {
        "state": "waiting_input",
        "operation_id": remote_id,
        "_terminal_operation_id": remote_id,
    })
    checkpoint = {"version": 4, "messages": [_receipt(journal_id, remote_id)]}
    with db.connect() as con:
        con.execute(
            "UPDATE tasks SET checkpoint_json = ? WHERE id = ?",
            (json.dumps(checkpoint), task["id"]),
        )

    finalized = core._finalize_terminal_journal_after_remote_control(
        task["id"],
        {
            "state": "interrupted",
            "operation_id": remote_id,
            "interrupted": True,
            "exit_code": None,
        },
    )

    assert finalized == [journal_id]
    operation = db.get_tool_operation(journal_id)
    assert operation["status"] == "completed"
    assert json.loads(operation["result_json"])["state"] == "interrupted"


def test_final_remote_result_can_finalize_receipts_kept_in_event_archive(monkeypatch, tmp_path):
    task = setup_db(monkeypatch, tmp_path)
    remote_id = "swerex-operation-3"
    journal_id = "terminal-call-archived"
    db.create_tool_operation(journal_id, task["id"], "terminal", {"command": "npx create-vite"})
    archive = [{"type": "message", "message": _receipt(journal_id, remote_id)}]

    completed = core._finalize_pending_terminal_tool_operations(
        task["id"], [], archive, remote_id,
        {"state": "interrupted", "exit_code": None, "interrupted": True},
        current_operation_id="terminal-call-final",
    )

    assert completed == [journal_id]
    result = json.loads(db.get_tool_operation(journal_id)["result_json"])
    assert result["state"] == "interrupted"
    assert result["interrupted"] is True
