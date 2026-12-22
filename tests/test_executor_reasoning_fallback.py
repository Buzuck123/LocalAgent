from types import SimpleNamespace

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


def test_executor_recovers_stop_after_reasoning_only_with_one_corrective_retry(monkeypatch):
    calls = []
    traces = []

    def fake_chat(messages, tools=None, *, reasoning=True, model=None, parent_request_id=None):
        calls.append({
            "messages": messages, "tools": tools, "reasoning": reasoning,
            "model": model, "parent_request_id": parent_request_id,
        })
        if len(calls) == 1:
            return {
                "model": model,
                "message": {
                    "role": "assistant", "content": "",
                    "thinking": "internal reasoning that must not be replayed",
                },
                "finish_reason": "stop",
            }
        return {
            "model": model,
            "message": {"role": "assistant", "content": "Implemented the stage."},
            "finish_reason": "stop",
        }

    monkeypatch.setattr(core, "_client_chat", fake_chat)
    monkeypatch.setattr(
        core, "_task_client",
        lambda: SimpleNamespace(last_generation_stats={"request_id": "request-first"}),
    )
    monkeypatch.setattr(
        core.db, "record_debug_trace",
        lambda *args, **kwargs: traces.append((args, kwargs)),
    )

    messages = [{"role": "user", "content": "stage prompt"}]
    tools = [{"type": "function", "function": {"name": "terminal"}}]
    result = core._executor_chat_with_reasoning_fallback(
        messages, tools, reasoning=True, model="bonsai2.5-27b"
    )

    assert result["message"]["content"] == "Implemented the stage."
    assert len(calls) == 2
    assert calls[0]["messages"] is messages
    assert calls[1]["messages"][:-1] == messages
    assert calls[1]["messages"][-1]["role"] == "user"
    assert "internal reasoning that must not be replayed" not in str(calls[1]["messages"][-1])
    assert "Continue the original task" in calls[1]["messages"][-1]["content"]
    assert calls[1]["tools"] is tools
    assert calls[1]["reasoning"] is False
    assert calls[1]["parent_request_id"] == "request-first"
    assert traces and traces[0][0][1] == "executor_empty_response_recovery"


def test_executor_recovers_reasoning_only_stop_even_if_reasoning_was_already_disabled(monkeypatch):
    calls = []

    def fake_chat(messages, tools=None, *, reasoning=True, model=None, parent_request_id=None):
        calls.append(reasoning)
        if len(calls) == 1:
            return {
                "message": {"content": "", "thinking": "reasoning"},
                "finish_reason": "stop",
            }
        return {"message": {"content": "Recovered answer"}, "finish_reason": "stop"}

    monkeypatch.setattr(core, "_client_chat", fake_chat)
    monkeypatch.setattr(
        core, "_task_client",
        lambda: SimpleNamespace(last_generation_stats={"request_id": "request-first"}),
    )
    monkeypatch.setattr(core.db, "record_debug_trace", lambda *args, **kwargs: None)

    result = core._executor_chat_with_reasoning_fallback([], [], reasoning=False)

    assert result["message"]["content"] == "Recovered answer"
    assert calls == [False, False]


def test_executor_does_not_retry_empty_stop_without_thinking_or_other_finish_reasons(monkeypatch):
    calls = []

    def fake_chat(messages, tools=None, *, reasoning=True, model=None, parent_request_id=None):
        calls.append(reasoning)
        if len(calls) == 1:
            return {"message": {"content": "", "thinking": ""}, "finish_reason": "stop"}
        return {"message": {"content": "", "thinking": "reasoning"}, "finish_reason": "content_filter"}

    monkeypatch.setattr(core, "_client_chat", fake_chat)
    monkeypatch.setattr(core.db, "record_debug_trace", lambda *args, **kwargs: None)

    core._executor_chat_with_reasoning_fallback([], [], reasoning=True)
    core._executor_chat_with_reasoning_fallback([], [], reasoning=True)

    assert calls == [True, True]


def test_executor_does_not_retry_response_with_tool_calls(monkeypatch):
    calls = []

    def fake_chat(messages, tools=None, *, reasoning=True, model=None):
        calls.append(reasoning)
        return {
            "message": {
                "role": "assistant", "content": "",
                "tool_calls": [{"id": "call-1", "function": {"name": "terminal"}}],
                "thinking": "reasoning",
            },
            "finish_reason": "stop",
        }

    monkeypatch.setattr(core, "_client_chat", fake_chat)
    result = core._executor_chat_with_reasoning_fallback([], [], reasoning=True)

    assert result["message"]["tool_calls"]
    assert calls == [True]
