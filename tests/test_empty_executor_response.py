from agent.core import (
    _assistant_response_has_usable_output,
    _project_has_source_artifacts,
    _software_stage_requires_source_artifacts,
)


def test_reasoning_only_response_is_not_usable_executor_output():
    assert not _assistant_response_has_usable_output({
        "role": "assistant", "content": "", "thinking": "long reasoning",
    })
    assert _assistant_response_has_usable_output({
        "role": "assistant", "content": "Implemented the stage.",
    })
    assert _assistant_response_has_usable_output({
        "role": "assistant", "content": "", "tool_calls": [{"id": "call-1"}],
    })
