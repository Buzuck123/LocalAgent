import json

from agent import web


def _operation(operation_id="op-1"):
    return {
        "operation_id": operation_id,
        "task_id": "task-1",
        "tool_name": "terminal",
        "status": "completed",
        "arguments_json": json.dumps({"command": "npm install"}),
        "result_json": None,
        "created_at": "2026-12-18T06:53:16+00:00",
        "updated_at": "2026-12-18T06:53:25+00:00",
    }


def test_operation_detail_recovers_terminal_output_from_checkpoint(monkeypatch):
    operation = _operation()
    output = "added 84 packages\n"
    checkpoint = {
        "version": 4,
        "messages": [{
            "role": "tool",
            "tool_name": "terminal",
            "_event_id": "tool-operation:op-1",
            "content": output,
            "_localagent_internal": {
                "state": "completed", "exit_code": 7, "duration_seconds": 4.2,
                "operation_id": "remote-op-1", "timed_out": False,
            },
        }],
    }
    monkeypatch.setattr(web.db, "get_task", lambda task_id: {
        "id": task_id, "checkpoint_json": json.dumps(checkpoint),
    })
    monkeypatch.setattr(web.db, "get_tool_operation", lambda operation_id: operation)

    result = web.task_operation_detail("task-1", "op-1")

    assert result["status"] == "completed"
    assert result["result"]["_terminal_text"] == output
    assert result["result"]["_terminal_output"] == output
    assert result["result"]["state"] == "completed"
    assert result["result"]["exit_code"] == 7
    assert result["result"]["duration_seconds"] == 4.2
    assert result["result"]["operation_id"] == "remote-op-1"


def test_compact_final_journal_result_merges_checkpoint_terminal_transcript(monkeypatch):
    operation = _operation()
    operation["result_json"] = json.dumps({
        "state": "completed",
        "exit_code": 0,
        "_terminal_operation_id": "remote-op-1",
    })
    checkpoint = {
        "version": 4,
        "messages": [{
            "role": "tool",
            "tool_name": "terminal",
            "_event_id": "tool-operation:op-1",
            "content": "Package name:",
            "_localagent_internal": {
                "state": "waiting_input",
                "operation_id": "remote-op-1",
                "_terminal_operation_id": "remote-op-1",
                "result_id": "tr_0123456789abcdef",
            },
        }],
        "tool_result_archive": {
            "tr_0123456789abcdef": json.dumps({
                "tool_name": "terminal",
                "arguments": {"command": "npx create-vite"},
                "content": "Package name:\n",
            }),
        },
    }
    monkeypatch.setattr(web.db, "get_task", lambda task_id: {
        "id": task_id, "checkpoint_json": json.dumps(checkpoint),
    })
    monkeypatch.setattr(web.db, "get_tool_operation", lambda operation_id: operation)

    detail = web.task_operation_detail("task-1", "op-1")

    assert detail["status"] == "completed"
    assert detail["result"]["state"] == "completed"
    assert detail["result"]["_terminal_text"] == "Package name:"
    assert detail["result"]["_terminal_output"] == "Package name:\n"


def test_checkpoint_fallback_restores_full_terminal_output_from_result_archive():
    operation = _operation()
    checkpoint = {
        "messages": [{
            "role": "tool",
            "tool_name": "terminal",
            "_event_id": "tool-operation:op-1",
            "content": "short preview\n[result_id=tr_0123456789abcdef]\n[Output truncated]",
            "_localagent_internal": {
                "state": "completed",
                "exit_code": 0,
                "result_id": "tr_0123456789abcdef",
            },
        }],
        "tool_result_archive": {
            "tr_0123456789abcdef": json.dumps({
                "tool_name": "terminal",
                "arguments": {"command": "npm install"},
                "content": "complete terminal output\nall lines retained",
            }),
        },
    }

    recovered = web._checkpoint_tool_receipt(checkpoint, operation)

    assert recovered["_terminal_text"].startswith("short preview")
    assert recovered["_terminal_output"] == "complete terminal output\nall lines retained"
    assert recovered["state"] == "completed"
    assert recovered["exit_code"] == 0


def test_archived_terminal_receipt_preserves_interrupted_and_timeout_metadata():
    for state, flags, expected_detail in (
        ("interrupted", {"interrupted": True}, "прервана"),
        ("timed_out", {"timed_out": True}, "тайм-аут"),
    ):
        operation = _operation(f"op-{state}")
        checkpoint = {
            "event_archive": [{
                "type": "message",
                "message": {
                    "role": "tool",
                    "tool_name": "terminal",
                    "_event_id": f"tool-operation:op-{state}",
                    "content": "prompt/output transcript",
                    "_localagent_internal": {
                        "state": state,
                        "exit_code": None,
                        "duration_seconds": 12.5,
                        **flags,
                    },
                },
            }],
        }

        recovered = web._checkpoint_tool_receipt(checkpoint, operation)
        status, detail = web._operation_status(operation, checkpoint)

        assert recovered["state"] == state
        assert recovered["duration_seconds"] == 12.5
        assert all(recovered[key] is value for key, value in flags.items())
        assert recovered["_terminal_text"] == "prompt/output transcript"
        assert recovered["_terminal_output"] == "prompt/output transcript"
        # Journal completion and the shell's terminal state are deliberately
        # separate concepts; UI detail retains the latter without redefining status.
        assert status == "completed"
        assert expected_detail in detail


def test_terminal_nonzero_exit_code_is_not_reported_as_tool_failure():
    operation = _operation()
    operation["result_json"] = json.dumps({
        "_terminal_text": "npm reported a package warning", "state": "completed", "exit_code": 1,
    })
    status, detail = web._operation_status(operation)
    assert status == "completed"
    assert "exit_code=1" in detail


def test_operation_status_uses_archived_checkpoint_receipt():
    operation = _operation()
    checkpoint = {
        "event_archive": [{
            "type": "message",
            "message": {
                "role": "tool",
                "tool_name": "terminal",
                "_event_id": "tool-operation:op-1",
                "content": "build passed",
                "_localagent_internal": {
                    "state": "completed", "exit_code": 5, "duration_seconds": 2.0,
                    "operation_id": "remote-archived-op",
                },
            },
        }],
    }

    status, detail = web._operation_status(operation, checkpoint)

    assert status == "completed"
    assert "exit_code=5" in detail
    recovered = web._checkpoint_tool_receipt(checkpoint, operation)
    assert recovered["operation_id"] == "remote-archived-op"
    assert recovered["duration_seconds"] == 2.0
