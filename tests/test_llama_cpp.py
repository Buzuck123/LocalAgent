import json

from agent.llama_cpp import LlamaCppClient
from agent.config import settings
from agent import core


def test_model_profile_uses_configured_server_context():
    client = LlamaCppClient()
    profile = client.model_profile("bonsai")
    assert profile["model"] == "bonsai"
    assert profile["num_ctx"] == settings.llama_cpp_context
    assert profile["source"] == "llama_cpp_config_fallback_unconfirmed"


def test_diagnostic_tool_receipt_uses_request_local_tool_catalog():
    diagnostic_tools = [{
        "type": "function",
        "function": {
            "name": "get_additional_terminal_diagnostics",
            "description": "Get a fresh terminal snapshot",
            "parameters": {
                "type": "object",
                "properties": {"reason": {"type": "string"}},
                "required": ["reason"],
            },
        },
    }]
    messages = [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "id": "call_diagnostic_snapshot",
                "type": "function",
                "function": {
                    "name": "get_additional_terminal_diagnostics",
                    "arguments": {"reason": "Check whether the operation is still running"},
                },
            }],
        },
        {
            "role": "tool",
            "tool_name": "get_additional_terminal_diagnostics",
            "content": '{"ok": true, "operation_state": "running"}',
        },
    ]

    result = LlamaCppClient._safe_messages(
        messages, "bonsai", tools=diagnostic_tools,
    )

    assert result[0]["tool_calls"][0]["function"]["name"] == "get_additional_terminal_diagnostics"
    assert result[1] == {
        "role": "tool",
        "content": '{"ok": true, "operation_state": "running"}',
        "tool_call_id": "call_diagnostic_snapshot",
    }


def test_openai_tool_receipt_is_paired_with_call_id():
    messages = [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "id": "call_123",
                "type": "function",
                "function": {"name": "terminal", "arguments": {"command": "pwd"}},
            }],
        },
        {"role": "tool", "tool_name": "terminal", "content": "working directory"},
    ]
    result = LlamaCppClient._safe_messages(messages, "bonsai")
    assert result[0]["tool_calls"][0]["function"]["arguments"] == '{"command": "pwd"}'
    assert result[1] == {
        "role": "tool", "content": "working directory", "tool_call_id": "call_123"
    }


def test_image_attachment_uses_openai_multimodal_content_parts(tmp_path):
    from PIL import Image
    image_path = tmp_path / "diagram.png"
    Image.new("RGB", (16, 12), "white").save(image_path)
    messages = [{
        "role": "user", "content": "Inspect this image",
        "attachments": [{"kind": "image", "name": "diagram.png", "path": str(image_path)}],
    }]
    result = LlamaCppClient._safe_messages(messages, "gemma4-12b")
    parts = result[0]["content"]
    assert parts[0] == {"type": "text", "text": "Inspect this image"}
    assert parts[1]["type"] == "text"
    assert parts[2]["type"] == "image_url"
    assert parts[2]["image_url"]["url"].startswith("data:image/png;base64,")


def test_trace_redacts_multimodal_payloads():
    result = LlamaCppClient._trace_safe_messages([{
        "role": "user", "content": [
            {"type": "text", "text": "look"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,SECRET"}},
        ],
    }])
    assert result[0]["content"][0]["text"] == "look"
    assert result[0]["content"][1] == {"type": "image_url", "payload": "[omitted]"}


def test_streaming_openai_tool_call_is_normalized(monkeypatch):
    monkeypatch.setattr("agent.core.estimate_tokens", lambda *args, **kwargs: 1000)
    from dataclasses import replace
    monkeypatch.setattr("agent.llama_cpp.settings", replace(settings, llama_cpp_context=65536))
    class FakeResponse:
        def __init__(self, lines):
            self.lines = lines
            self.closed = False

        def __iter__(self):
            return iter(self.lines)

        def close(self):
            self.closed = True

    class FakeOpener:
        def __init__(self, response):
            self.response = response
            self.request = None

        def open(self, request, timeout=None):
            self.request = request
            return self.response

    chunks = [
        {"choices": [{"delta": {"tool_calls": [{
            "index": 0, "id": "call_abc", "type": "function",
            "function": {"name": "terminal", "arguments": '{"command": '},
        }]}}]},
        {"choices": [{"delta": {"tool_calls": [{
            "function": {"arguments": '"pwd"}'},
        }]}}]},
        {"choices": [{"delta": {}}], "usage": {"prompt_tokens": 120, "completion_tokens": 8}},
    ]
    response = FakeResponse([("data: " + json.dumps(item) + "\n\n").encode() for item in chunks]
                            + [b"data: [DONE]\n\n"])
    opener = FakeOpener(response)
    client = LlamaCppClient()
    monkeypatch.setattr(client, "_count_prompt_tokens", lambda *args, **kwargs: None)
    client.opener = opener
    sanitizer_calls = []
    original_safe_messages = client._safe_messages

    def capture_safe_messages(messages, model, tools=None):
        sanitizer_calls.append(tools)
        return original_safe_messages(messages, model, tools=tools)

    monkeypatch.setattr(client, "_safe_messages", capture_safe_messages)
    monkeypatch.setattr("agent.llama_cpp._current_task_id", lambda: "task-1")
    trace_events = []
    monkeypatch.setattr("agent.llama_cpp.db.record_debug_trace",
                        lambda task_id, event_type, payload, **kwargs: trace_events.append(
                            (event_type, dict(payload))) or "trace-event")

    request_tools = [{
        "type": "function",
        "function": {
            "name": "terminal",
            "description": "Run terminal",
            "parameters": {"type": "object", "properties": {"command": {"type": "string"}}},
        },
    }]
    result = client.chat(
        [{"role": "user", "content": "show cwd"}],
        tools=request_tools,
        model="bonsai",
    )
    assert sanitizer_calls == [request_tools]

    assert result["message"]["tool_calls"][0]["id"] == "call_abc"
    assert result["message"]["tool_calls"][0]["function"]["arguments"] == {"command": "pwd"}
    assert result["eval_count"] == 8
    assert response.closed is True
    assert opener.request.full_url.endswith("/chat/completions")
    sent_payload = json.loads(opener.request.data.decode("utf-8"))
    assert sent_payload["stream_options"] == {"include_usage": True}
    assert sent_payload["max_tokens"] == 32768
    assert client.last_generation_stats["num_predict"] == 32768
    assert client.last_generation_stats["current_prompt_tokens"] == 120
    request_event = next(payload for event, payload in trace_events if event == "llm_request")
    response_event = next(payload for event, payload in trace_events if event == "llm_response")
    assert request_event["request_id"] == response_event["request_id"]
    assert request_event["request_id"] == client.last_generation_stats["request_id"]
    assert request_event["parent_request_id"] is None





def test_generation_budget_uses_confirmed_selected_model_context(monkeypatch):
    class FakeResponse:
        def __iter__(self):
            chunk = {"choices": [{"delta": {"content": "The"}, "finish_reason": "stop"}]}
            return iter([
                ("data: " + json.dumps(chunk) + "\n\n").encode(),
                b"data: [DONE]\n\n",
            ])

        def close(self):
            pass

    class FakeOpener:
        def __init__(self):
            self.payload = None

        def open(self, request, timeout=None):
            self.payload = json.loads(request.data.decode("utf-8"))
            return FakeResponse()

    model = "qwen35-4b"
    client = LlamaCppClient()
    monkeypatch.setattr(client, "_count_prompt_tokens", lambda *args, **kwargs: None)
    opener = FakeOpener()
    client.opener = opener
    monkeypatch.setattr("agent.core.estimate_tokens", lambda *args, **kwargs: 65767)
    monkeypatch.setattr(client, "model_profile", lambda selected: {
        "model": selected,
        "num_ctx": 131072,
        "runtime_context_limit": 131072,
        "runtime_context_confirmed": True,
        "source": "llama_cpp_router_args",
    })

    context_token = core._CURRENT_MODEL_CONTEXT.set(65536)
    model_token = core._CURRENT_MODEL_OVERRIDE.set(model)
    try:
        client.chat([{"role": "user", "content": "Continue implementation"}], model=model)
    finally:
        core._CURRENT_MODEL_CONTEXT.reset(context_token)
        core._CURRENT_MODEL_OVERRIDE.reset(model_token)

    assert opener.payload["max_tokens"] == 65305
    assert client.last_generation_stats["num_ctx"] == 131072
    assert core._CURRENT_MODEL_CONTEXT.get() is None

def test_streaming_response_preserves_length_finish_reason(monkeypatch):
    class FakeResponse:
        def __init__(self, lines):
            self.lines = lines
        def __iter__(self):
            return iter(self.lines)
        def close(self):
            pass

    class FakeOpener:
        def __init__(self, response):
            self.response = response
        def open(self, request, timeout=None):
            return self.response

    chunks = [
        {
            "choices": [{
                "delta": {"reasoning_content": "long internal reasoning"},
                "finish_reason": "length",
            }],
            "usage": {"prompt_tokens": 64, "completion_tokens": 8192},
        },
    ]
    response = FakeResponse(
        [("data: " + json.dumps(item) + "\n\n").encode() for item in chunks]
        + [b"data: [DONE]\n\n"]
    )
    client = LlamaCppClient()
    monkeypatch.setattr(client, "_count_prompt_tokens", lambda *args, **kwargs: None)
    client.opener = FakeOpener(response)

    result = client.chat([{"role": "user", "content": "implement the stage"}], model="bonsai")

    assert result["message"]["content"] == ""
    assert result["message"]["thinking"] == "long internal reasoning"
    assert result["eval_count"] == 8192
    assert result["finish_reason"] == "length"
    assert client.last_generation_stats["finish_reason"] == "length"



def test_document_visuals_are_marked_for_multimodal_delivery(tmp_path):
    receipt = {
        "ok": True,
        "result": {
            "kind": "text",
            "extracted_text": "Readable document text",
            "note": "Document has rendered visual pages.",
        },
    }
    from PIL import Image
    image_path = tmp_path / "page.png"
    Image.new("RGB", (10, 10), "white").save(image_path)
    messages = [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "id": "call_load_file",
                "type": "function",
                "function": {"name": "load_file_for_model", "arguments": "{}"},
            }],
        },
        {
            "role": "tool",
            "tool_name": "load_file_for_model",
            "tool_call_id": "call_load_file",
            "content": json.dumps(receipt),
        },
        {
            "role": "user",
            "content": "Media extracted from report.pdf has been supplied alongside the tool result.",
            "attachments": [{"kind": "image", "name": "report-page-1.png", "path": str(image_path)}],
        },
    ]
    result = LlamaCppClient._safe_messages(messages, "bonsai")
    prior = json.loads(result[1]["content"])
    assert prior["result"]["visual_media_delivery"] == "attached_to_llama_cpp_multimodal_request"
    assert "мультимодальный API llama.cpp" in prior["result"]["note"]
    assert result[2]["content"][0]["text"].startswith("Media extracted")
    assert result[2]["content"][-1]["type"] == "image_url"


def test_multiple_system_messages_are_merged_at_the_beginning():
    messages = [
        {"role": "user", "content": "First user turn"},
        {"role": "system", "content": "Primary agent instructions"},
        {"role": "assistant", "content": "Previous response"},
        {"role": "system", "content": "Current plan instructions"},
        {"role": "user", "content": "Continue"},
    ]

    result = LlamaCppClient._safe_messages(messages, "bonsai")

    system_messages = [item for item in result if item["role"] == "system"]
    assert len(system_messages) == 1
    assert result[0] is system_messages[0]
    assert "Primary agent instructions" in result[0]["content"]
    assert "Current plan instructions" in result[0]["content"]
    assert [item["content"] for item in result if item["role"] == "user"] == [
        "First user turn", "Continue"
    ]
    assert [item["role"] for item in result[1:]] == [
        "user", "assistant", "user"
    ]


def test_router_model_list_and_selection_use_server_ids(monkeypatch):
    client = LlamaCppClient()
    payload = {
        "data": [
            {"id": "gemma4-12b", "context_length": 262144,
             "status": {"value": "unloaded", "args": ["llama-server", "--ctx-size", "65536"]}},
            {"id": "qwen35-9b", "context_length": 262144,
             "status": {"value": "unloaded", "args": ["llama-server", "--ctx-size=202752"]}},
        ]
    }
    monkeypatch.setattr(client, "_json_request", lambda path: payload)
    monkeypatch.setattr(
        client, "_server_json_request",
        lambda path: (_ for _ in ()).throw(AssertionError("/props must not override Router argv")),
    )
    models = client.models()
    assert [item["name"] for item in models["models"]] == ["gemma4-12b", "qwen35-9b"]
    assert [item["runtime_context_limit"] for item in models["models"]] == [65536, 202752]
    assert "context_length" not in models["models"][0]
    assert models["selected_model"] in {"gemma4-12b", "qwen35-9b"}

    profile = client.model_profile("qwen35-9b")
    assert profile["num_ctx"] == 202752
    assert profile["runtime_context_limit"] == 202752
    assert profile["source"] == "llama_cpp_router_args"
    assert "model_context_length" not in profile
    assert client.select_model("qwen35-9b")["selected_model"] == "qwen35-9b"


def test_router_model_without_context_arg_does_not_use_another_models_props(monkeypatch):
    client = LlamaCppClient()
    monkeypatch.setattr(client, "_json_request", lambda path: {
        "data": [{"id": "unloaded-model", "status": {"value": "unloaded", "args": ["llama-server"]}}]
    })
    monkeypatch.setattr(
        client, "_server_json_request",
        lambda path: {"default_generation_settings": {"n_ctx": 262144}},
    )
    profile = client.model_profile("unloaded-model")
    assert profile["num_ctx"] == settings.llama_cpp_context
    assert profile["source"] == "llama_cpp_config_fallback_unconfirmed"
    assert profile["runtime_context_confirmed"] is False


def test_context_size_from_router_args_handles_separate_and_equals_forms():
    assert LlamaCppClient._context_size_from_args(
        ["llama-server", "--ctx-size", "202752"]
    ) == 202752
    assert LlamaCppClient._context_size_from_args(
        ["llama-server", "--ctx-size=65536"]
    ) == 65536
    assert LlamaCppClient._context_size_from_args(
        ["llama-server", "--ctx-size", "0"]
    ) is None


def test_audio_attachment_uses_openai_input_audio_shape(tmp_path):
    audio_path = tmp_path / "speech.wav"
    audio_path.write_bytes(b"RIFF" + b"\x00" * 40)
    messages = [{
        "role": "user", "content": "Transcribe this",
        "attachments": [{"kind": "audio", "name": "speech.wav", "path": str(audio_path)}],
    }]
    result = LlamaCppClient._safe_messages(messages, "gemma4-12b")
    audio_part = next(part for part in result[0]["content"] if part["type"] == "input_audio")
    assert audio_part["input_audio"]["format"] == "wav"
    assert audio_part["input_audio"]["data"]



def test_qwen_video_attachment_sends_frames_without_extracting_audio(tmp_path, monkeypatch):
    from agent import attachments

    video = tmp_path / "clip.mp4"
    video.write_bytes(b"video")
    frame = tmp_path / "frame.jpg"
    frame.write_bytes(b"jpeg")
    monkeypatch.setattr(attachments, "ATTACHMENT_ROOT", tmp_path)
    monkeypatch.setattr(
        attachments, "extract_video_frames",
        lambda path, max_frames=60: {
            "duration_seconds": 3.0,
            "frames": [{"path": str(frame), "timestamp_seconds": 1.0}],
            "frame_count": 1,
        },
    )

    def forbidden_audio(*args, **kwargs):
        raise AssertionError("audio extraction must not run for Qwen")

    monkeypatch.setattr(attachments, "extract_video_audio", forbidden_audio)
    result = LlamaCppClient._safe_messages([{
        "role": "user", "content": "Analyze video",
        "attachments": [{"kind": "video", "name": "clip.mp4", "path": str(video)}],
    }], "qwen3.5:9b")
    assert any(part.get("type") == "image_url" for part in result[0]["content"])
    assert not any(part.get("type") == "input_audio" for part in result[0]["content"])


def test_gemma_video_attachment_includes_audio(tmp_path, monkeypatch):
    from agent import attachments

    video = tmp_path / "clip.mp4"
    video.write_bytes(b"video")
    frame = tmp_path / "frame.jpg"
    frame.write_bytes(b"jpeg")
    audio = tmp_path / "audio.wav"
    audio.write_bytes(b"RIFF" + b"\\x00" * 40)
    monkeypatch.setattr(attachments, "ATTACHMENT_ROOT", tmp_path)
    monkeypatch.setattr(
        attachments, "extract_video_frames",
        lambda path, max_frames=60: {
            "duration_seconds": 3.0,
            "frames": [{"path": str(frame), "timestamp_seconds": 1.0}],
            "frame_count": 1,
        },
    )
    monkeypatch.setattr(
        attachments, "extract_video_audio",
        lambda path, max_seconds=30.0: {"path": str(audio)},
    )
    result = LlamaCppClient._safe_messages([{
        "role": "user", "content": "Analyze video",
        "attachments": [{"kind": "video", "name": "clip.mp4", "path": str(video)}],
    }], "gemma4-12b")
    assert any(part.get("type") == "image_url" for part in result[0]["content"])
    assert any(part.get("type") == "input_audio" for part in result[0]["content"])


def test_qwen_standalone_audio_is_not_attached(tmp_path):
    audio_path = tmp_path / "speech.wav"
    audio_path.write_bytes(b"RIFF" + b"\\x00" * 40)
    result = LlamaCppClient._safe_messages([{
        "role": "user", "content": "Transcribe",
        "attachments": [{"kind": "audio", "name": "speech.wav", "path": str(audio_path)}],
    }], "qwen3.5:9b")
    assert not any(part.get("type") == "input_audio" for part in result[0]["content"])
    assert any("не поддерживает анализ аудио" in part.get("text", "") for part in result[0]["content"])


def test_reasoning_false_sends_per_request_none_override(monkeypatch):
    class FakeResponse:
        def __iter__(self):
            chunk = {"choices": [{"delta": {"content": "Done"}, "finish_reason": "stop"}]}
            return iter([
                ("data: " + json.dumps(chunk) + "\n\n").encode(),
                b"data: [DONE]\n\n",
            ])

        def close(self):
            pass

    class FakeOpener:
        def __init__(self):
            self.payload = None

        def open(self, request, timeout=None):
            self.payload = json.loads(request.data.decode("utf-8"))
            return FakeResponse()

    client = LlamaCppClient()
    monkeypatch.setattr(client, "_count_prompt_tokens", lambda *args, **kwargs: None)
    opener = FakeOpener()
    client.opener = opener

    result = client.chat(
        [{"role": "user", "content": "continue"}],
        reasoning=False,
        model="bonsai2.5-27b",
    )

    assert result["message"]["content"] == "Done"
    assert opener.payload["reasoning_effort"] == "none"


def test_reasoning_true_leaves_router_reasoning_effort_unchanged(monkeypatch):
    class FakeResponse:
        def __iter__(self):
            chunk = {"choices": [{"delta": {"content": "Done"}, "finish_reason": "stop"}]}
            return iter([
                ("data: " + json.dumps(chunk) + "\n\n").encode(),
                b"data: [DONE]\n\n",
            ])

        def close(self):
            pass

    class FakeOpener:
        def __init__(self):
            self.payload = None

        def open(self, request, timeout=None):
            self.payload = json.loads(request.data.decode("utf-8"))
            return FakeResponse()

    client = LlamaCppClient()
    monkeypatch.setattr(client, "_count_prompt_tokens", lambda *args, **kwargs: None)
    opener = FakeOpener()
    client.opener = opener

    client.chat(
        [{"role": "user", "content": "continue"}],
        reasoning=True,
        model="bonsai2.5-27b",
    )

    assert "reasoning_effort" not in opener.payload


def test_llama_cpp_exact_input_token_counter_uses_chat_completion_endpoint(monkeypatch):
    client = LlamaCppClient()
    captured = {}

    def fake_json_request(path, *, method="GET", payload=None, timeout=None):
        captured.update(path=path, method=method, payload=payload, timeout=timeout)
        return {"input_tokens": 40643}

    monkeypatch.setattr(client, "_json_request", fake_json_request)
    messages = [{"role": "user", "content": "Review the completed stage"}]
    tools = [{"type": "function", "function": {"name": "terminal"}}]

    count = client._count_prompt_tokens("qwen35-9b", messages, tools=tools, reasoning=False)

    assert count == 40643
    assert captured["path"] == "/chat/completions/input_tokens"
    assert captured["method"] == "POST"
    assert captured["payload"] == {
        "model": "qwen35-9b",
        "messages": messages,
        "tools": tools,
        "tool_choice": "auto",
        "reasoning_effort": "none",
    }


def test_generation_budget_prefers_exact_server_token_count(monkeypatch):
    class FakeResponse:
        def __iter__(self):
            chunk = {"choices": [{"delta": {"content": "Decision"}, "finish_reason": "stop"}]}
            return iter([
                ("data: " + json.dumps(chunk) + "\n\n").encode(),
                b"data: [DONE]\n\n",
            ])

        def close(self):
            pass

    class FakeOpener:
        def __init__(self):
            self.payload = None

        def open(self, request, timeout=None):
            self.payload = json.loads(request.data.decode("utf-8"))
            return FakeResponse()

    client = LlamaCppClient()
    opener = FakeOpener()
    client.opener = opener
    monkeypatch.setattr(client, "_count_prompt_tokens", lambda *args, **kwargs: 40643)
    monkeypatch.setattr("agent.core.estimate_tokens", lambda *args, **kwargs: 65536)
    monkeypatch.setattr(client, "model_profile", lambda selected: {
        "model": selected,
        "num_ctx": 65536,
        "runtime_context_limit": 65536,
        "runtime_context_confirmed": True,
        "source": "llama_cpp_router_args",
    })

    client.chat([{"role": "user", "content": "Review stage"}], model="qwen35-9b")

    assert opener.payload["max_tokens"] == 24893
    assert client.last_generation_stats["estimated_prompt_tokens"] == 40643
    assert client.last_generation_stats["prompt_estimate_source"] == "llama_cpp_exact"


def test_input_token_counter_retries_after_transient_failure(monkeypatch):
    import time
    from agent.llama_cpp import LlamaCppClient

    client = LlamaCppClient()
    calls = []
    def fake_request(*args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("Cannot connect to llama.cpp: temporary timeout")
        return {"input_tokens": 123}

    monkeypatch.setattr(client, "_json_request", fake_request)
    assert client._count_prompt_tokens("model", [{"role": "user", "content": "hello"}]) is None
    assert client._input_token_count_supported is not False
    # Expire the short backoff without sleeping.
    client._input_token_count_retry_after = time.monotonic() - 1
    assert client._count_prompt_tokens("model", [{"role": "user", "content": "hello"}]) == 123
    assert len(calls) == 2


def test_input_token_counter_disables_only_on_explicit_unsupported_status(monkeypatch):
    from agent.llama_cpp import LlamaCppClient

    client = LlamaCppClient()
    monkeypatch.setattr(
        client, "_json_request",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("llama.cpp HTTP 404: not found")),
    )
    assert client._count_prompt_tokens("model", [{"role": "user", "content": "hello"}]) is None
    assert client._input_token_count_supported is False


def test_input_token_counter_retries_after_malformed_response(monkeypatch):
    from agent.llama_cpp import LlamaCppClient

    client = LlamaCppClient()
    responses = iter([{}, {"input_tokens": 77}])
    monkeypatch.setattr(client, "_json_request", lambda *args, **kwargs: next(responses))
    assert client._count_prompt_tokens("model", [{"role": "user", "content": "hello"}]) is None
    assert client._input_token_count_supported is not False
    client._input_token_count_retry_after = 0
    assert client._count_prompt_tokens("model", [{"role": "user", "content": "hello"}]) == 77
