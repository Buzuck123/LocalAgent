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
