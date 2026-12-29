import pytest

from agent import core, tools


def test_ask_model_uses_clean_context_fixed_model_and_no_tools(monkeypatch):
    calls = []

    def fake_chat(messages, tools=None, reasoning=True, model=None, target_client=None):
        calls.append((messages, tools, reasoning, model, target_client))
        return {"model": model, "message": {"content": "isolated answer"}}

    auxiliary_client = object()
    monkeypatch.setattr(core, "client", object())
    monkeypatch.setattr(core, "llama_cpp_aux_client", auxiliary_client)
    monkeypatch.setattr(core, "_client_chat", fake_chat)
    result = core._ask_model_tool(
        {"prompt": "Analyze this independently"},
        conversation_id="conversation-1",
        context_messages=[{"role": "user", "content": "PRIVATE MAIN TASK CONTEXT"}],
        main_model="qwen3.5:9b",
        context_limit=32768,
    )

    assert result["ok"] is True
    assert result["answer"] == "isolated answer"
    assert len(calls) == 1
    messages, tool_schemas, reasoning, model, target_client = calls[0]
    assert tool_schemas is None
    assert model == "gemma4-12b"
    assert target_client is auxiliary_client
    assert reasoning is True
    assert len(messages) == 2
    assert "PRIVATE MAIN TASK CONTEXT" not in str(messages)
    assert messages[1]["content"] == "Analyze this independently"


def test_ask_model_requires_nonempty_prompt():
    with pytest.raises(ValueError, match="prompt"):
        core._ask_model_tool(
            {"prompt": "  "},
            conversation_id="conversation-1",
            context_messages=[],
            main_model="qwen3.5:9b",
            context_limit=32768,
        )


def test_ask_model_attaches_supported_container_text_file(monkeypatch):
    loaded_paths = []
    calls = []

    def fake_load(path, *, conversation_id):
        loaded_paths.append((path, conversation_id))
        return {
            "ok": True, "kind": "text", "name": "notes.txt",
            "extracted_text": "file payload", "size_bytes": 12,
        }

    def fake_chat(messages, tools=None, reasoning=True, model=None, target_client=None):
        calls.append((messages, target_client))
        return {"message": {"content": "reviewed"}}

    auxiliary_client = object()
    monkeypatch.setattr(core, "client", object())
    monkeypatch.setattr(core, "llama_cpp_aux_client", auxiliary_client)
    from agent import sandbox_manager as sandbox_manager_module
    monkeypatch.setattr(sandbox_manager_module.sandbox_manager, "inspect_path", lambda *args: "file")
    monkeypatch.setattr(tools, "load_file_for_model", fake_load)
    monkeypatch.setattr(core, "_client_chat", fake_chat)
    result = core._ask_model_tool(
        {"prompt": "Review", "file": "/etc/notes.txt"},
        conversation_id="conversation-2",
        context_messages=[],
        main_model="qwen3.5:9b",
        context_limit=32768,
    )

    assert result["answer"] == "reviewed"
    assert loaded_paths == [("/etc/notes.txt", "conversation-2")]
    assert "file payload" in calls[0][0][1]["content"]
    assert calls[0][1] is auxiliary_client


def test_ask_model_rejects_unsupported_file_type_before_download(monkeypatch):
    def should_not_load(*args, **kwargs):
        raise AssertionError("unsupported file must be rejected before download")

    from agent import sandbox_manager as sandbox_manager_module
    monkeypatch.setattr(sandbox_manager_module.sandbox_manager, "inspect_path", lambda *args: "file")
    monkeypatch.setattr(tools, "load_file_for_model", should_not_load)
    with pytest.raises(ValueError, match="Unsupported file format"):
        core._ask_model_tool(
            {"prompt": "Review", "file": "/tmp/archive.bin"},
            conversation_id="conversation-3",
            context_messages=[],
            main_model="qwen3.5:9b",
            context_limit=32768,
        )


def test_ask_model_reports_gemma_context_overflow(monkeypatch):
    monkeypatch.setattr(core, "client", object())
    def overflow(*args, **kwargs):
        raise RuntimeError("prompt exceeds context length")

    monkeypatch.setattr(core, "_client_chat", lambda *args, **kwargs: overflow(*args, **kwargs))
    result = core._ask_model_tool(
        {"prompt": "Analyze"},
        conversation_id="conversation-4",
        context_messages=[],
        main_model="qwen3.5:9b",
        context_limit=32768,
    )

    assert result["ok"] is True
    assert result["context_overflow"] is True
    assert "exceeded the context window" in result["warning"]
    assert "No model response was received" in result["answer"]


def test_ask_model_still_runs_when_initial_executor_result_budget_is_zero(monkeypatch):
    called = []
    monkeypatch.setattr(core, "_task_client", lambda: object())
    monkeypatch.setattr(core, "llama_cpp_aux_client", object())

    def fake_chat(messages, tools=None, reasoning=True, model=None, target_client=None):
        called.append(True)
        return {"message": {"content": "Auxiliary answer"}}

    monkeypatch.setattr(core, "_client_chat", fake_chat)
    result = core._ask_model_tool(
        {"prompt": "Analyze"},
        conversation_id="conversation-5",
        context_messages=[{"role": "user", "content": "x" * 50000}],
        main_model="gemma4:12b",
        context_limit=2048,
    )
    assert called == [True]
    assert result["ok"] is True
    assert result["answer"] == "Auxiliary answer"
    assert result["_model_visible_limit_chars"] == 0


def test_ask_model_is_advertised_with_only_prompt_and_optional_file():
    schema = next(
        item["function"]
        for item in tools.TOOL_DEFINITIONS
        if item["function"]["name"] == "ask_model"
    )
    assert schema["parameters"]["required"] == ["prompt"]
    assert set(schema["parameters"]["properties"]) == {"prompt", "file"}


def test_ask_model_rejects_input_above_shared_32k_budget(monkeypatch):
    monkeypatch.setattr(core, "estimate_tokens", lambda messages, model=None: 33001)
    from agent import sandbox_manager as sandbox_manager_module
    monkeypatch.setattr(sandbox_manager_module.sandbox_manager, "inspect_path", lambda *args: "file")
    monkeypatch.setattr(
        tools, "load_file_for_model",
        lambda path, *, conversation_id: {
            "ok": True, "kind": "text", "name": "notes.txt",
            "extracted_text": "some text", "size_bytes": 9,
        },
    )
    called = []
    monkeypatch.setattr(core, "_client_chat", lambda *args, **kwargs: called.append(True))
    result = core._ask_model_tool(
        {"prompt": "Review", "file": "/tmp/notes.txt"},
        conversation_id="conversation-budget",
        context_messages=[],
        main_model="qwen3.5:9b",
        context_limit=32768,
    )
    assert result["ok"] is False
    assert result["input_budget_tokens"] == 32000
    assert not called


def test_ask_model_unloads_primary_ollama_before_calling_llama_cpp(monkeypatch):
    events = []
    primary = core.OllamaClient()
    monkeypatch.setattr(primary, "unload", lambda model=None: events.append(("unload", model)) or {"unloaded": True})
    auxiliary = object()
    monkeypatch.setattr(core, "client", primary)
    monkeypatch.setattr(core, "llama_cpp_aux_client", auxiliary)

    def fake_chat(messages, tools=None, reasoning=True, model=None, target_client=None):
        events.append(("chat", model, target_client))
        return {"model": model, "message": {"content": "Gemma answer"}}

    monkeypatch.setattr(core, "_client_chat", fake_chat)
    result = core._ask_model_tool(
        {"prompt": "Analyze"}, conversation_id="conversation-unload",
        context_messages=[], main_model="qwen35-9b", context_limit=65536,
    )
    assert result["answer"] == "Gemma answer"
    assert events[0] == ("unload", "qwen35-9b")
    assert events[1] == ("chat", "gemma4-12b", auxiliary)


def test_ask_model_does_not_start_gemma_if_ollama_unload_fails(monkeypatch):
    primary = core.OllamaClient()
    monkeypatch.setattr(primary, "unload", lambda model=None: (_ for _ in ()).throw(RuntimeError("unload failed")))
    monkeypatch.setattr(core, "client", primary)
    called = []
    monkeypatch.setattr(core, "_client_chat", lambda *args, **kwargs: called.append(True))
    with pytest.raises(RuntimeError, match="unload failed"):
        core._ask_model_tool(
            {"prompt": "Analyze"}, conversation_id="conversation-unload-failed",
            context_messages=[], main_model="qwen35-9b", context_limit=65536,
        )
    assert not called

def test_ask_model_explains_that_directory_is_not_a_file(monkeypatch):
    def should_not_load(*args, **kwargs):
        raise AssertionError("a directory must be rejected before file loading")

    from agent import sandbox_manager as sandbox_manager_module
    monkeypatch.setattr(sandbox_manager_module.sandbox_manager, "inspect_path", lambda *args: "directory")
    monkeypatch.setattr(tools, "load_file_for_model", should_not_load)

    with pytest.raises(ValueError, match="A directory was provided instead of a file") as exc:
        core._ask_model_tool(
            {"prompt": "Review this folder", "file": "/workspace/game_logic"},
            conversation_id="conversation-directory",
            context_messages=[],
            main_model="qwen3.5:9b",
            context_limit=32768,
        )

    assert "full path to the required file" in str(exc.value)


def test_ask_model_reports_missing_path_separately(monkeypatch):
    from agent import sandbox_manager as sandbox_manager_module
    monkeypatch.setattr(sandbox_manager_module.sandbox_manager, "inspect_path", lambda *args: "missing")

    with pytest.raises(FileNotFoundError, match="File not found in the container"):
        core._ask_model_tool(
            {"prompt": "Review", "file": "/workspace/missing.js"},
            conversation_id="conversation-missing",
            context_messages=[],
            main_model="qwen3.5:9b",
            context_limit=32768,
        )

