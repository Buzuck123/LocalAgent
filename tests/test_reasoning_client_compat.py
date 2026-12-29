from agent import core


def test_client_without_reasoning_parameter_remains_supported(monkeypatch):
    calls = []

    class LegacyClient:
        def chat(self, messages, tools=None):
            calls.append((messages, tools))
            return {"message": {"content": "ok"}}

    monkeypatch.setattr(core, "client", LegacyClient())
    result = core._client_chat([{"role": "user", "content": "test"}], None, reasoning=False)

    assert result["message"]["content"] == "ok"
    assert len(calls) == 1
    assert calls[0][0][0]["content"] == "test"


def test_client_with_reasoning_parameter_receives_selected_mode(monkeypatch):
    calls = []

    class ReasoningClient:
        def chat(self, messages, tools=None, reasoning=True):
            calls.append(reasoning)
            return {"message": {"content": "ok"}}

    monkeypatch.setattr(core, "client", ReasoningClient())
    core._client_chat([{"role": "user", "content": "test"}], None, reasoning=False)

    assert calls == [False]


def test_executor_reasoning_fallback_only_for_empty_length_completion():
    from agent.core import _executor_needs_reasoning_fallback

    assert _executor_needs_reasoning_fallback(
        {"finish_reason": "length"}, {"content": "", "thinking": "long reasoning"}, True, {}
    ) is True
    assert _executor_needs_reasoning_fallback(
        {"finish_reason": "length"}, {"content": "", "tool_calls": [{"id": "call_1"}]}, True, {}
    ) is False
    assert _executor_needs_reasoning_fallback(
        {"finish_reason": "stop"}, {"content": ""}, True, {"finish_reason": "length"}
    ) is False
    assert _executor_needs_reasoning_fallback(
        {"finish_reason": "length"}, {"content": ""}, False, {}
    ) is False
