import json

from agent import core
from agent.context_builder import build_context_package


class SequenceClient:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def chat(self, messages, tools=None, reasoning=True):
        self.calls.append([dict(message) for message in messages])
        return {"message": {"content": self.responses.pop(0)}}


def test_plan_validation_retry_continues_same_dialogue(monkeypatch):
    client = SequenceClient([
        "Only one stage",
        "- Inspect the existing project\n- Implement the requested changes",
    ])
    monkeypatch.setattr(core, "_client_chat", lambda messages, tools=None, reasoning=True, model=None:
                        client.chat(messages, tools, reasoning))
    plan = core._create_plan_with_retries("Build a multi-stage application", model="planner-test")

    assert len(plan["steps"]) == 2
    assert len(client.calls) == 2
    first, second = client.calls
    assert first[0] == second[0]
    assert first[1]["content"] == second[1]["content"]
    assert sum(
        1 for message in second
        if message.get("role") == "user" and message.get("content") == "Build a multi-stage application"
    ) == 1
    assert second[-2] == {"role": "assistant", "content": "Only one stage"}
    assert second[-1]["role"] == "user"
    assert "failed validation" in second[-1]["content"]
    assert "Do not repeat the original request" in second[-1]["content"]


def test_context_builder_reduction_retry_continues_same_dialogue(monkeypatch):
    import agent.context as context_module

    monkeypatch.setattr(context_module, "estimate_tokens", lambda messages, model=None:
                        100 if "Too large" in messages[0]["content"] else 5)
    calls = []

    def llm(messages, tools=None):
        calls.append([dict(message) for message in messages])
        content = "Too large package" if len(calls) == 1 else "# Compact context"
        return {"message": {"content": content}}

    package = build_context_package(
        llm,
        "# Project knowledge",
        {"description": "Implement API", "expected_result": "API works"},
        token_budget=10,
    )

    assert package == "# Compact context"
    assert len(calls) == 2
    assert calls[0][0] == calls[1][0]
    assert calls[0][1] == calls[1][1]
    assert calls[1][-2] == {"role": "assistant", "content": "Too large package"}
    assert calls[1][-1]["role"] == "user"
    assert "Do not repeat the Project Knowledge or stage input" in calls[1][-1]["content"]


def test_strategy_reconsideration_uses_and_extends_direct_history(monkeypatch):
    client = SequenceClient(['{"mode":"plan","reason":"Failures reveal independent work"}'])
    monkeypatch.setattr(core, "_task_client", lambda: client)
    monkeypatch.setattr(core.db, "record_debug_trace", lambda *args, **kwargs: None)
    messages = [
        {"role": "system", "content": "Direct agent system prompt"},
        {"role": "user", "content": "Original task: build a project"},
        {"role": "assistant", "content": "I inspected the current project."},
        {"role": "tool", "tool_name": "terminal", "content": "A command failed"},
    ]

    strategy = core.reconsider_execution_mode_after_errors(
        "build a project",
        [{"error": "A command failed"}],
        conversation_messages=messages,
    )

    assert strategy == "plan"
    assert len(client.calls) == 1
    sent = client.calls[0]
    assert sent[:4] == messages[:4]
    assert sent[0]["content"] == "Direct agent system prompt"
    assert sent[1]["content"] == "Original task: build a project"
    assert "Recent failure evidence" in sent[-1]["content"]
    assert messages[-1] == {
        "role": "assistant",
        "content": '{"mode":"plan","reason":"Failures reveal independent work"}',
    }
