import json
import uuid

from agent.core import (
    _build_executor_stage_messages,
    _parse_step_decision,
    _task_project_root,
)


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
        "success_criteria": ["The CSV has the expected columns"],
        "task_prompt": "Read the provided source CSV and normalize its columns.",
    }

    executor_messages = _build_executor_stage_messages(messages, step, task_id)

    serialized = json.dumps(executor_messages, ensure_ascii=False)
    assert original_goal not in serialized
    assert "Previous stage transcript sentinel" not in serialized
    assert "Prepare the input dataset" in serialized
    assert "normalized CSV file exists" in serialized
    assert _task_project_root(task_id) in serialized


def test_revise_step_decision_requires_a_fresh_stage_instruction():
    decision = _parse_step_decision(json.dumps({
        "decision": "revise_step",
        "reason": "The current approach did not produce the expected result.",
        "task_prompt": "Use a different approach and preserve the useful existing artifacts.",
    }))
    assert decision["decision"] == "revise_step"
    assert "different approach" in decision["task_prompt"]


def test_continue_step_decision_requires_clarification():
    decision = _parse_step_decision(json.dumps({
        "decision": "continue_step",
        "reason": "The stage is partially complete.",
        "task_prompt": "Finish the remaining normalization and report the output path.",
    }))
    assert decision["decision"] == "continue_step"
    assert "remaining normalization" in decision["task_prompt"]


def test_task_project_root_is_scoped_to_uuid():
    task_id = str(uuid.uuid4())
    assert _task_project_root(task_id) == f"/host-workspace/work/{task_id}"
