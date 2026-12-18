from agent import core


def test_executor_retries_length_limited_reasoning_only_response_without_thinking(monkeypatch):
    calls = []

    def fake_chat(messages, tools=None, *, reasoning=True, model=None, parent_request_id=None):
        calls.append({"reasoning": reasoning, "model": model, "messages": messages, "tools": tools})
        if reasoning:
            return {
                "model": model,
                "message": {"role": "assistant", "content": "", "thinking": "long reasoning"},
                "finish_reason": "length",
                "eval_count": 8192,
            }
        return {
            "model": model,
            "message": {"role": "assistant", "content": "Implemented the stage."},
            "finish_reason": "stop",
        }

    monkeypatch.setattr(core, "_client_chat", fake_chat)
    monkeypatch.setattr(core.db, "record_debug_trace", lambda *args, **kwargs: None)

    messages = [{"role": "user", "content": "stage prompt"}]
    tools = [{"type": "function", "function": {"name": "terminal"}}]
    result = core._executor_chat_with_reasoning_fallback(
        messages, tools, reasoning=True, model="bonsai2.5-27b"
    )

    assert result["message"]["content"] == "Implemented the stage."
    assert [call["reasoning"] for call in calls] == [True, False]
    assert all(call["messages"] is messages for call in calls)
    assert all(call["tools"] is tools for call in calls)
    assert all(call["model"] == "bonsai2.5-27b" for call in calls)


def test_executor_does_not_retry_length_limited_response_with_tool_calls(monkeypatch):
    calls = []

    def fake_chat(messages, tools=None, *, reasoning=True, model=None):
        calls.append(reasoning)
        return {
            "message": {
                "role": "assistant", "content": "",
                "tool_calls": [{"id": "call-1", "function": {"name": "terminal"}}],
            },
            "finish_reason": "length",
        }

    monkeypatch.setattr(core, "_client_chat", fake_chat)
    result = core._executor_chat_with_reasoning_fallback([], [], reasoning=True)

    assert result["message"]["tool_calls"]
    assert calls == [True]


def test_executor_does_not_retry_other_finish_reasons_or_already_disabled_reasoning(monkeypatch):
    calls = []

    def fake_chat(messages, tools=None, *, reasoning=True, model=None):
        calls.append(reasoning)
        return {
            "message": {"role": "assistant", "content": "", "thinking": "reasoning"},
            "finish_reason": "stop",
        }

    monkeypatch.setattr(core, "_client_chat", fake_chat)
    core._executor_chat_with_reasoning_fallback([], [], reasoning=True)
    core._executor_chat_with_reasoning_fallback([], [], reasoning=False)

    assert calls == [True, False]
