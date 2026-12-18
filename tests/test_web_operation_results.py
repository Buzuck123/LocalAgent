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
            },
        }],
    }

    status, detail = web._operation_status(operation, checkpoint)

    assert status == "completed"
    assert "Операция завершена" in detail
