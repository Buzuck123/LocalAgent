import json
import uuid

from agent.core import _build_executor_stage_messages, _parse_step_decision, _task_project_root


def test_executor_stage_context_does_not_include_original_user_goal():
    task_id = str(uuid.uuid4())
    original_goal = "PRIVATE-ORIGINAL-GOAL-SENTINEL"
    messages = [
        {"role": "system", "content": "Base LocalAgent system prompt"},
        {"role": "user", "content": original_goal},
        {"role": "assistant", "content": "Previous stage transcript sentinel"},
    ]
    step = {
        "id": "step_1",
        "description": "Prepare the input dataset",
        "expected_result": "A normalized CSV file exists",
        "task_prompt": "Read the provided source CSV and normalize its columns.",
    }
    executor_messages = _build_executor_stage_messages(messages, step, task_id)
    serialized = json.dumps(executor_messages, ensure_ascii=False)
    assert original_goal not in serialized
    assert "Previous stage transcript sentinel" not in serialized
    assert "Prepare the input dataset" in serialized
    assert "normalized CSV file exists" in serialized
    assert _task_project_root(task_id) in serialized


def test_planner_decision_protocol_accepts_only_agreed_action_names():
    decision = _parse_step_decision(json.dumps({"decision": "accept", "reason": "Useful result accepted"}))
    assert decision["decision"] == "complete_step"
    assert decision["reason"] == "Useful result accepted"
    assert "verification" not in decision


def test_legacy_planner_action_names_are_rejected():
    for action in ("complete_step", "continue_step", "revise_step", "question"):
        try:
            _parse_step_decision(json.dumps({"decision": action, "reason": "No migration compatibility"}))
        except ValueError:
            pass
        else:
            raise AssertionError(f"Legacy decision {action} must be rejected")


def test_revise_stage_requires_fresh_executor_instruction():
    decision = _parse_step_decision(json.dumps({
        "decision": "revise_stage",
        "reason": "The current approach did not produce the expected result.",
        "task_prompt": "Use a different approach and preserve useful artifacts.",
    }))
    assert decision["decision"] == "revise_step"
    assert "different approach" in decision["task_prompt"]


def test_continue_requires_additional_instruction():
    decision = _parse_step_decision(json.dumps({
        "decision": "continue",
        "reason": "The stage is partially complete.",
        "task_prompt": "Finish the remaining normalization and report the output path.",
    }))
    assert decision["decision"] == "continue_step"
    assert "remaining normalization" in decision["task_prompt"]


def test_task_project_root_uses_readable_task_directory_name():
    task_id = str(uuid.uuid4())
    root = _task_project_root(task_id)
    assert root.startswith("/host-workspace/tasks/task-")
    assert root.endswith(task_id.replace("-", "")[:8])
    assert "/work/" not in root
