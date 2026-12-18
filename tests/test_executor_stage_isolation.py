import json
import uuid

from agent.core import _build_executor_stage_messages


def _stage(stage_id="step_2", instruction="Work only on the current stage"):
    return {
        "id": stage_id,
        "description": f"Description for {stage_id}",
        "expected_result": f"Expected result for {stage_id}",
        "task_prompt": instruction,
        "context_package": f"Context package for {stage_id}",
    }


def _serialize(messages):
    return json.dumps(messages, ensure_ascii=False)


def test_next_stage_does_not_inherit_previous_stage_tool_receipts():
    previous_stage_receipt = "PREVIOUS-STAGE-TOOL-OUTPUT-SENTINEL"
    previous_stage_call = {
        "role": "assistant",
        "content": "",
        "tool_calls": [{
            "id": "call_previous",
            "type": "function",
            "function": {"name": "terminal", "arguments": "{}"},
        }],
    }
    previous_stage_tool = {
        "role": "tool",
        "tool_call_id": "call_previous",
        "content": previous_stage_receipt,
    }
    messages = [
        {"role": "system", "content": "Base system prompt"},
        {"role": "user", "content": "Previous stage prompt"},
        previous_stage_call,
        previous_stage_tool,
    ]

    result = _build_executor_stage_messages(messages, _stage(), str(uuid.uuid4()))

    assert len(result) == 2
    assert [message["role"] for message in result] == ["system", "user"]
    assert previous_stage_receipt not in _serialize(result)
    assert "Previous stage prompt" not in _serialize(result)
    assert "Description for step_2" in _serialize(result)


def test_unscoped_checkpoint_transcript_is_not_imported_into_new_stage():
    unscoped_tool_output = "LEGACY-CHECKPOINT-RECEIPT-SENTINEL"
    unscoped_messages = [
        {"role": "system", "content": "Base system prompt"},
        {"role": "user", "content": "Old stage"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "id": "unscoped_call",
                "type": "function",
                "function": {"name": "terminal", "arguments": "{}"},
            }],
        },
        {"role": "tool", "tool_call_id": "unscoped_call", "content": unscoped_tool_output},
    ]
    # A transcript without a current-stage binding is untrusted history.
    result = _build_executor_stage_messages(unscoped_messages, _stage(), str(uuid.uuid4()))

    assert unscoped_tool_output not in _serialize(result)
    assert "Old stage" not in _serialize(result)
    assert len(result) == 2


def test_pending_tool_call_from_old_transcript_is_not_copied_into_new_stage():
    pending_command = "PENDING-OLD-STAGE-COMMAND-SENTINEL"
    messages = [
        {"role": "system", "content": "Base system prompt"},
        {"role": "assistant", "content": "", "tool_calls": [{
            "id": "pending_old",
            "type": "function",
            "function": {
                "name": "terminal",
                "arguments": json.dumps({"command": pending_command}),
            },
        }]},
    ]

    result = _build_executor_stage_messages(messages, _stage(), str(uuid.uuid4()))

    assert pending_command not in _serialize(result)
    assert "pending_old" not in _serialize(result)
    assert all(message["role"] != "tool" for message in result)


def test_revised_stage_uses_new_instruction_without_previous_attempt_receipts():
    previous_attempt = "PREVIOUS-ATTEMPT-OUTPUT-SENTINEL"
    messages = [
        {"role": "system", "content": "Base system prompt"},
        {"role": "assistant", "content": previous_attempt},
        {"role": "tool", "tool_call_id": "old_call", "content": previous_attempt},
    ]
    revised_instruction = "Use an alternative implementation approach."

    result = _build_executor_stage_messages(
        messages,
        _stage(stage_id="step_2", instruction=revised_instruction),
        str(uuid.uuid4()),
    )
    serialized = _serialize(result)
    payload = json.loads(result[1]["content"])

    assert previous_attempt not in serialized
    assert payload["stage_instruction"] == revised_instruction
    assert len(result) == 2


def test_stage_context_is_rebuilt_from_current_stage_not_prior_stage_history():
    task_id = str(uuid.uuid4())
    current_stage = _stage(stage_id="step_3")
    old_messages = [
        {"role": "system", "content": "Base system prompt"},
        {"role": "user", "content": "FIRST-STAGE-USER-SENTINEL"},
        {"role": "assistant", "content": "FIRST-STAGE-REPORT-SENTINEL"},
        {"role": "tool", "content": "FIRST-STAGE-TOOL-SENTINEL"},
    ]

    first_build = _build_executor_stage_messages(old_messages, current_stage, task_id)
    second_build = _build_executor_stage_messages(
        [{"role": "system", "content": "Base system prompt"}],
        current_stage,
        task_id,
    )

    assert first_build == second_build
    assert "FIRST-STAGE-USER-SENTINEL" not in _serialize(first_build)
    assert "FIRST-STAGE-REPORT-SENTINEL" not in _serialize(first_build)
    assert "FIRST-STAGE-TOOL-SENTINEL" not in _serialize(first_build)
