from pathlib import Path
from types import SimpleNamespace

import pytest

from agent import comfyui, workflow_registry


PNG = b"\x89PNG\r\n\x1a\n" + b"test-image"


class FakeResponse:
    def __init__(self, *, payload=None, content=b""):
        self._payload = payload or {}
        self.content = content
        self.text = ""

    def json(self):
        return self._payload

    def raise_for_status(self):
        return None


def _graph():
    return {
        "2": {"class_type": "Flux2Scheduler", "inputs": {"width": 512, "height": 512}},
        "3": {"class_type": "CFGGuider", "inputs": {"positive": ["17", 0]}},
        "6": {"class_type": "EmptyFlux2LatentImage", "inputs": {"width": 512, "height": 512}},
        "10": {"class_type": "RandomNoise", "inputs": {"noise_seed": 0}},
        "11": {"class_type": "CLIPTextEncode", "inputs": {"text": ""}},
        "13": {"class_type": "SaveImage", "inputs": {}},
        "15": {"class_type": "LoadImage", "inputs": {"image": "old.png"}},
        "16": {"class_type": "VAEEncode", "inputs": {}},
        "17": {"class_type": "ReferenceLatent", "inputs": {}},
    }


def _manifest():
    return {
        "supports_reference": True,
        "nodes": {
            "prompt": "11", "seed": "10", "scheduler": "2", "latent": "6",
            "guider": "3", "reference_image": "15", "reference_encode": "16",
            "reference_latent": "17", "output": "13",
        },
        "constraints": {
            "min_dimension": 256, "max_dimension": 1024,
            "multiple_of": 16, "max_pixels": 500000,
        },
    }


def test_validate_dimensions_is_strict_and_enforces_pixel_budget():
    manifest = _manifest()
    assert workflow_registry.validate_dimensions(512, 512, manifest) == (512, 512)
    with pytest.raises(ValueError, match="multiples of 16"):
        workflow_registry.validate_dimensions(513, 512, manifest)
    with pytest.raises(ValueError, match="maximum"):
        workflow_registry.validate_dimensions(1024, 512, manifest)
    with pytest.raises(ValueError):
        workflow_registry.validate_dimensions(True, 512, manifest)


def test_load_registered_flux_workflow_and_manifest():
    graph, manifest = workflow_registry.load_workflow("flux2_klein_4b")
    assert graph["3"]["inputs"]["positive"] == ["17", 0]
    assert manifest["supports_reference"] is True
    assert manifest["nodes"]["output"] == "13"


def test_text_to_image_switches_conditioning_and_does_not_mutate_source(
    tmp_path, monkeypatch
):
    graph = _graph()
    original = _graph()
    manifest = _manifest()
    monkeypatch.setattr(comfyui, "load_workflow", lambda workflow_id: (graph, manifest))
    monkeypatch.setattr(comfyui, "validate_dimensions", workflow_registry.validate_dimensions)
    monkeypatch.setattr(comfyui, "_free_comfyui_models_and_verify_vram", lambda: None)
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    monkeypatch.setattr(comfyui, "settings", SimpleNamespace(
        database_path=data_dir / "agent.sqlite3",
        comfyui_generation_timeout=30, comfyui_request_timeout=30,
    ))
    from agent import attachments, sandbox_manager as sandbox_module
    monkeypatch.setattr(attachments, "ATTACHMENT_ROOT", data_dir / "attachments")
    uploaded = {}

    class FakeSandbox:
        def upload_file(self, conversation_id, source, display_name):
            uploaded["bytes"] = Path(source).read_bytes()
            return "/workspace/uploads/" + display_name

    monkeypatch.setattr(sandbox_module, "sandbox_manager", FakeSandbox())

    def fake_request(method, path, *, payload=None, params=None, **kwargs):
        if method == "GET" and path == "/queue":
            return FakeResponse(payload={"queue_running": [], "queue_pending": []})
        if method == "POST" and path == "/prompt":
            uploaded["graph"] = payload["prompt"]
            return FakeResponse(payload={"prompt_id": "job-1"})
        if method == "GET" and path == "/history/job-1":
            return FakeResponse(payload={
                "job-1": {
                    "status": {"completed": True, "status_str": "success"},
                    "outputs": {"13": {"images": [{"filename": "result.png", "subfolder": "", "type": "output"}]}},
                }
            })
        if method == "GET" and path == "/view":
            return FakeResponse(content=PNG)
        raise AssertionError((method, path))

    monkeypatch.setattr(comfyui, "_request", fake_request)
    result = comfyui.generate_image(
        "conversation-1", "A tiny red house", width=512, height=512, seed=123
    )

    sent = uploaded["graph"]
    assert sent["11"]["inputs"]["text"] == "A tiny red house"
    assert sent["10"]["inputs"]["noise_seed"] == 123
    assert sent["2"]["inputs"]["width"] == sent["6"]["inputs"]["width"] == 512
    assert sent["3"]["inputs"]["positive"] == ["11", 0]
    assert not {"15", "16", "17"} & set(sent)
    assert graph == original  # registry graph remains unchanged
    assert uploaded["bytes"] == PNG
    assert result["container_path"].startswith("/workspace/uploads/")
    assert Path(result["_model_attachment"]["path"]).is_file()


def test_reference_generation_keeps_reference_branch_and_uploads_image(
    tmp_path, monkeypatch
):
    graph = _graph()
    manifest = _manifest()
    monkeypatch.setattr(comfyui, "load_workflow", lambda workflow_id: (graph, manifest))
    monkeypatch.setattr(comfyui, "_free_comfyui_models_and_verify_vram", lambda: None)
    from agent import attachments, sandbox_manager as sandbox_module
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    monkeypatch.setattr(comfyui, "settings", SimpleNamespace(
        database_path=data_dir / "agent.sqlite3",
        comfyui_generation_timeout=30, comfyui_request_timeout=30,
    ))
    monkeypatch.setattr(attachments, "ATTACHMENT_ROOT", data_dir / "attachments")
    monkeypatch.setattr(comfyui, "_upload_reference", lambda path: "uploaded-reference.png")
    captured = {}

    class FakeSandbox:
        def download_file(self, conversation_id, source_path, target_path, *, max_bytes=None):
            target_path.parent.mkdir(parents=True, exist_ok=True)
            target_path.write_bytes(PNG)
            return target_path

        def upload_file(self, conversation_id, source, display_name):
            return "/workspace/uploads/" + display_name

    monkeypatch.setattr(sandbox_module, "sandbox_manager", FakeSandbox())

    def fake_request(method, path, *, payload=None, **kwargs):
        if method == "GET" and path == "/queue":
            return FakeResponse(payload={"queue_running": [], "queue_pending": []})
        if method == "POST" and path == "/prompt":
            captured["graph"] = payload["prompt"]
            return FakeResponse(payload={"prompt_id": "job-2"})
        if method == "GET" and path == "/history/job-2":
            return FakeResponse(payload={
                "job-2": {
                    "status": {"completed": True, "status_str": "success"},
                    "outputs": {"13": {"images": [{"filename": "result.png"}]}},
                }
            })
        if method == "GET" and path == "/view":
            return FakeResponse(content=PNG)
        raise AssertionError((method, path))

    monkeypatch.setattr(comfyui, "_request", fake_request)
    result = comfyui.generate_image(
        "conversation-2", "Use the reference", reference_image="/workspace/ref.png"
    )
    sent = captured["graph"]
    assert sent["15"]["inputs"]["image"] == "uploaded-reference.png"
    assert sent["3"]["inputs"]["positive"] == ["17", 0]
    assert {"15", "16", "17"} <= set(sent)
    assert result["reference_used"] is True


def test_generate_image_rejects_parallel_generation(monkeypatch):
    assert comfyui._GENERATION_LOCK.acquire(blocking=False)
    try:
        with pytest.raises(comfyui.ComfyUIError, match="already running"):
            comfyui.generate_image("conversation", "prompt")
    finally:
        comfyui._GENERATION_LOCK.release()


def test_pending_timed_out_generation_blocks_new_jobs_until_history_finishes(monkeypatch):
    comfyui._PENDING_PROMPT_ID = "previous-job"
    monkeypatch.setattr(
        comfyui, "_request",
        lambda *args, **kwargs: FakeResponse(payload={
            "previous-job": {"status": {"completed": False, "status_str": "running"}}
        }),
    )
    with pytest.raises(comfyui.ComfyUIError, match="still running"):
        comfyui._ensure_no_previous_generation()
    assert comfyui._PENDING_PROMPT_ID == "previous-job"

    monkeypatch.setattr(
        comfyui, "_request",
        lambda *args, **kwargs: FakeResponse(payload={
            "previous-job": {"status": {"completed": True, "status_str": "success"}}
        }),
    )
    comfyui._ensure_no_previous_generation()
    assert comfyui._PENDING_PROMPT_ID is None


def test_comfyui_free_endpoint_and_vram_stats_are_checked(monkeypatch):
    calls = []

    def fake_request(method, path, *, payload=None, **kwargs):
        calls.append((method, path, payload))
        if method == "POST" and path == "/free":
            return FakeResponse(payload={"status": "success"})
        if method == "GET" and path == "/system_stats":
            return FakeResponse(payload={"devices": [
                {"name": "AMD GPU", "vram_total": 8 * 1024**3, "vram_free": 7.5 * 1024**3},
            ]})
        raise AssertionError((method, path, payload))

    monkeypatch.setattr(comfyui, "_request", fake_request)
    monkeypatch.setattr(comfyui.time, "sleep", lambda _: None)
    comfyui._free_comfyui_models_and_verify_vram()
    assert calls[0] == (
        "POST", "/free", {"unload_models": True, "free_memory": True}
    )
    assert calls[1][0:2] == ("GET", "/system_stats")


def test_comfyui_vram_not_released_blocks_llama_restore(monkeypatch):
    monkeypatch.setattr(comfyui, "_request", lambda method, path, **kwargs:
        FakeResponse(payload={"status": "success"}) if path == "/free" else
        FakeResponse(payload={"devices": [
            {"name": "AMD GPU", "vram_total": 8 * 1024**3, "vram_free": 2 * 1024**3},
        ]}))
    monkeypatch.setattr(comfyui.time, "sleep", lambda _: None)
    monkeypatch.setattr(comfyui.time, "monotonic", iter([0, 0, 31]).__next__)
    with pytest.raises(comfyui.ComfyUIError, match="VRAM release was not confirmed"):
        comfyui._free_comfyui_models_and_verify_vram()


def test_llama_router_models_are_unloaded_and_restored_for_comfyui(monkeypatch):
    monkeypatch.setattr(comfyui, "settings", SimpleNamespace(
        llm_provider="llama_cpp", llama_cpp_url="http://127.0.0.1:8081/v1",
    ))
    calls = []
    unloaded = False

    def fake_request(method, path, *, payload=None, timeout=30):
        nonlocal unloaded
        calls.append((method, path, payload))
        if method == "GET" and path == "/models":
            return FakeResponse(payload={"data": [
                {"id": "qwen3.5:9b", "status": {"value": "unloaded" if unloaded else "loaded"}},
                {"id": "gemma4:12b", "status": {"value": "unloaded"}},
            ]})
        if method == "POST" and path == "/models/unload":
            unloaded = True
            return FakeResponse(payload={"success": True})
        if method == "POST" and path == "/models/load":
            return FakeResponse(payload={"success": True})
        raise AssertionError((method, path, payload))

    monkeypatch.setattr(comfyui, "_llama_router_request", fake_request)
    loaded = comfyui._unload_llama_models_for_image_generation()
    assert loaded == ["qwen3.5:9b"]
    assert calls == [
        ("GET", "/models", None),
        ("POST", "/models/unload", {"model": "qwen3.5:9b"}),
        ("GET", "/models", None),
    ]
    comfyui._restore_llama_models_after_image_generation(loaded)
    assert calls[-1] == ("POST", "/models/load", {"model": "qwen3.5:9b"})


def test_llama_router_unload_failure_blocks_generation(monkeypatch):
    monkeypatch.setattr(comfyui, "settings", SimpleNamespace(
        llm_provider="llama_cpp", llama_cpp_url="http://127.0.0.1:8081/v1",
    ))
    monkeypatch.setattr(
        comfyui, "_llama_router_request",
        lambda method, path, **kwargs: FakeResponse(payload={"data": [
            {"id": "model-a", "status": {"value": "loaded"}},
        ]}) if method == "GET" else FakeResponse(payload={"success": False}),
    )
    with pytest.raises(comfyui.ComfyUIError, match="did not confirm unloading"):
        comfyui._unload_llama_models_for_image_generation()


def test_image_tool_result_is_forwarded_as_a_model_attachment():
    import json
    from agent.core import _build_tool_messages

    result = {
        "ok": True,
        "filename": "generated.png",
        "_model_attachment": {
            "kind": "image", "name": "generated.png",
            "path": "/tmp/generated.png", "source": "managed_attachment",
        },
    }
    messages = _build_tool_messages("generate_image", json.dumps({"result": result}))
    assert messages[0]["role"] == "tool"
    assert messages[1]["role"] == "user"
    assert messages[1]["attachments"][0]["kind"] == "image"
    assert messages[1]["attachments"][0]["path"] == "/tmp/generated.png"


def test_comfyui_busy_queue_blocks_new_generation(monkeypatch):
    monkeypatch.setattr(
        comfyui, "_request",
        lambda *args, **kwargs: FakeResponse(payload={
            "queue_running": [["job", "prompt"]], "queue_pending": []
        }),
    )
    with pytest.raises(comfyui.ComfyUIError, match="ComfyUI is busy"):
        comfyui._ensure_comfyui_idle()


def test_generate_image_tool_contract_and_failure_policy():
    from agent.tools import TOOL_DEFINITIONS
    from agent.orchestration import classify_failure, validate_tool_call

    definition = next(
        item["function"] for item in TOOL_DEFINITIONS
        if item["function"]["name"] == "generate_image"
    )
    assert definition["parameters"]["required"] == ["prompt"]
    validated = validate_tool_call(
        "generate_image", {"prompt": "A test image", "width": 512, "height": 512},
        TOOL_DEFINITIONS,
    )
    assert validated["schema_validated"] is True
    failure = classify_failure("generate_image", {"prompt": "A test image"}, "ComfyUI timeout")
    assert failure["tool_effect"] == "mutating"
    assert failure["retry_safe_without_state_check"] is False
