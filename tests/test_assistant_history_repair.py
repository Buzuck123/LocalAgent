from agent.core import _prepare_messages_for_next_model_turn


def test_adjacent_assistant_tool_call_fragments_are_coalesced():
    messages = [
        {"role": "system", "content": "system"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "terminal", "arguments": "{}"}}],
        },
        {
            "role": "assistant",
            "content": "additional fragment",
            "tool_calls": [{"id": "call_2", "type": "function", "function": {"name": "terminal", "arguments": "{}"}}],
        },
        {"role": "tool", "tool_name": "terminal", "content": "result 1"},
        {"role": "tool", "tool_name": "terminal", "content": "result 2"},
    ]

    prepared = _prepare_messages_for_next_model_turn(messages)

    assistant_messages = [message for message in prepared if message.get("role") == "assistant"]
    assert len(assistant_messages) == 1
    assert [call["id"] for call in assistant_messages[0]["tool_calls"]] == ["call_1", "call_2"]
    assert assistant_messages[0]["content"] == "additional fragment"
    assert prepared[-1]["role"] == "tool"


def test_adjacent_assistant_text_fragments_still_merge_and_get_user_turn():
    prepared = _prepare_messages_for_next_model_turn([
        {"role": "assistant", "content": "part one"},
        {"role": "assistant", "content": "part two"},
    ])

    assert prepared[0]["content"] == "part one\\n\\npart two"
    assert prepared[-1]["role"] == "user"
