from agent.core import _assistant_response_has_usable_output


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
