"""Synchronous, bounded ComfyUI image generation service."""
from __future__ import annotations

import copy
import io
import os
import secrets
import threading
import time
import uuid
from pathlib import Path
from urllib.parse import quote

import requests

from .config import settings
from .workflow_registry import load_workflow, validate_dimensions

_GENERATION_LOCK = threading.Lock()
_PENDING_PROMPT_ID: str | None = None
_HTTP = requests.Session()
_HTTP.trust_env = False
MAX_REFERENCE_BYTES = 12 * 1024 * 1024
MAX_OUTPUT_BYTES = 12 * 1024 * 1024


class ComfyUIError(RuntimeError):
    """ComfyUI is unavailable or failed to produce a valid image."""


def _base_url() -> str:
    return settings.comfyui_url.rstrip("/")


def _request(method: str, path: str, *, payload=None, params=None, files=None, timeout=None):
    url = _base_url() + path
    try:
        response = _HTTP.request(
            method, url, json=payload, params=params, files=files,
            timeout=timeout or settings.comfyui_request_timeout,
        )
        response.raise_for_status()
        return response
    except requests.RequestException as exc:
        detail = ""
        if getattr(exc, "response", None) is not None:
            detail = exc.response.text[:1000]
        raise ComfyUIError(f"ComfyUI request failed ({path}): {exc} {detail}".strip()) from exc


def _managed_attachment_root() -> Path:
    from .attachments import ATTACHMENT_ROOT

    if ATTACHMENT_ROOT.is_symlink():
        raise ComfyUIError("Attachment root cannot be a symbolic link")
    ATTACHMENT_ROOT.mkdir(parents=True, exist_ok=True)
    root = ATTACHMENT_ROOT.resolve()
    root.relative_to(settings.database_path.parent.resolve())
    return root


def _upload_reference(path: Path) -> str:
    if path.stat().st_size <= 0 or path.stat().st_size > MAX_REFERENCE_BYTES:
        raise ValueError("Reference image must be non-empty and no larger than 12 MB")
    from .attachments import _valid_image_signature
    import mimetypes

    mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    raw = path.read_bytes()
    if mime not in {"image/png", "image/jpeg", "image/webp", "image/gif"} or not _valid_image_signature(mime, raw):
        raise ValueError("Reference file is not a supported, valid image")
    response = _request(
        "POST", "/upload/image",
        files={"image": (path.name, io.BytesIO(raw), mime)},
        timeout=60,
    )
    try:
        result = response.json()
    except ValueError as exc:
        raise ComfyUIError("ComfyUI returned invalid JSON after reference upload") from exc
    name = result.get("name") if isinstance(result, dict) else None
    if not isinstance(name, str) or not name:
        raise ComfyUIError("ComfyUI did not return the uploaded reference filename")
    return name


def _ensure_no_previous_generation() -> None:
    """Do not submit another job while a timed-out ComfyUI job may still run."""
    global _PENDING_PROMPT_ID
    if not _PENDING_PROMPT_ID:
        return
    response = _request(
        "GET", "/history/" + quote(_PENDING_PROMPT_ID, safe=""), timeout=15,
    )
    try:
        history = response.json()
    except ValueError as exc:
        raise ComfyUIError("Cannot verify the previous ComfyUI generation state") from exc
    record = history.get(_PENDING_PROMPT_ID) if isinstance(history, dict) else None
    if not isinstance(record, dict):
        # ComfyUI may prune old history entries. An empty queue is sufficient
        # evidence that the timed-out job is no longer executing.
        _ensure_comfyui_idle()
        _PENDING_PROMPT_ID = None
        return
    status = record.get("status") if isinstance(record.get("status"), dict) else {}
    status_text = str(status.get("status_str", "")).lower()
    if status.get("completed") is True or status_text in {"success", "completed", "error", "failed"}:
        _PENDING_PROMPT_ID = None
        return
    raise ComfyUIError(
        f"Previous ComfyUI generation {_PENDING_PROMPT_ID} is still running; "
        "wait for it to finish before starting another."
    )


def _ensure_comfyui_idle() -> None:
    """Protect against jobs started outside LocalAgent or before a process restart."""
    response = _request("GET", "/queue", timeout=15)
    try:
        queue = response.json()
    except ValueError as exc:
        raise ComfyUIError("Cannot verify the ComfyUI queue state") from exc
    if not isinstance(queue, dict):
        raise ComfyUIError("ComfyUI returned an invalid queue status")
    running = queue.get("queue_running")
    pending = queue.get("queue_pending")
    if not isinstance(running, list) or not isinstance(pending, list):
        raise ComfyUIError("ComfyUI returned an incomplete queue status")
    if running or pending:
        raise ComfyUIError(
            f"ComfyUI is busy (running={len(running)}, pending={len(pending)}); "
            "wait until its queue is empty before requesting another image."
        )


def _wait_for_history(prompt_id: str, timeout: int) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        response = _request("GET", "/history/" + quote(prompt_id, safe=""), timeout=30)
        try:
            history = response.json()
        except ValueError as exc:
            raise ComfyUIError("ComfyUI returned invalid history JSON") from exc
        record = history.get(prompt_id) if isinstance(history, dict) else None
        if isinstance(record, dict):
            status = record.get("status") if isinstance(record.get("status"), dict) else {}
            status_text = str(status.get("status_str", "")).lower()
            messages = status.get("messages", [])
            if status_text in {"error", "failed"}:
                raise ComfyUIError(f"ComfyUI execution failed: {str(messages)[:2000]}")
            if status.get("completed") is True or status_text in {"success", "completed"}:
                return record
        time.sleep(2)
    raise TimeoutError(
        f"ComfyUI generation exceeded {timeout} seconds (prompt_id={prompt_id}); "
        "the queued generation may still be running."
    )


def _extract_output(record: dict, output_node: str) -> tuple[bytes, str]:
    outputs = record.get("outputs") if isinstance(record.get("outputs"), dict) else {}
    node_output = outputs.get(output_node) if isinstance(outputs.get(output_node), dict) else {}
    images = node_output.get("images") if isinstance(node_output.get("images"), list) else []
    if not images:
        raise ComfyUIError(f"Workflow completed but output node {output_node} produced no image")
    image_info = images[0]
    if not isinstance(image_info, dict):
        raise ComfyUIError("ComfyUI returned malformed image metadata")
    filename = image_info.get("filename")
    subfolder = image_info.get("subfolder", "")
    image_type = image_info.get("type", "output")
    if not isinstance(filename, str) or Path(filename).name != filename or "/" in filename or chr(92) in filename:
        raise ComfyUIError("ComfyUI returned an unsafe output filename")
    if (not isinstance(subfolder, str) or Path(subfolder).is_absolute()
            or ".." in Path(subfolder).parts or chr(92) in subfolder):
        raise ComfyUIError("ComfyUI returned an unsafe output subfolder")
    if image_type != "output":
        raise ComfyUIError("The configured workflow must return an output image")
    response = _request(
        "GET", "/view",
        params={"filename": filename, "subfolder": subfolder, "type": image_type},
        timeout=120,
    )
    raw = response.content
    if not raw or len(raw) > MAX_OUTPUT_BYTES:
        raise ComfyUIError("Generated image is empty or exceeds the 12 MB output limit")
    if not raw.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ComfyUIError("The configured workflow must return a PNG image")
    return raw, filename


def _free_comfyui_models_and_verify_vram() -> None:
    """Unload ComfyUI models and verify its reported free VRAM before restoring llama.cpp."""
    response = _request(
        "POST", "/free", payload={"unload_models": True, "free_memory": True}, timeout=120,
    )
    try:
        result = response.json()
    except ValueError as exc:
        raise ComfyUIError("ComfyUI /free returned invalid JSON; refusing to reload llama.cpp") from exc
    if not isinstance(result, dict):
        raise ComfyUIError("ComfyUI /free returned an invalid response; refusing to reload llama.cpp")

    # ComfyUI reports device VRAM totals/free through /system_stats. Poll briefly
    # because model unload and allocator cleanup may not be reflected immediately.
    deadline = time.monotonic() + 30
    last_seen = "unavailable"
    while time.monotonic() < deadline:
        stats_response = _request("GET", "/system_stats", timeout=30)
        try:
            stats = stats_response.json()
        except ValueError as exc:
            raise ComfyUIError("ComfyUI /system_stats returned invalid JSON; refusing to reload llama.cpp") from exc
        devices = stats.get("devices") if isinstance(stats, dict) else None
        if not isinstance(devices, list) or not devices:
            raise ComfyUIError("ComfyUI cannot report GPU memory in /system_stats; refusing to reload llama.cpp")
        gpu_devices = [
            device for device in devices if isinstance(device, dict)
            and "vram_total" in device and "vram_free" in device
        ]
        if not gpu_devices:
            raise ComfyUIError("ComfyUI /system_stats has no VRAM totals/free fields; refusing to reload llama.cpp")
        # Require at least 90% of the largest GPU's VRAM to be free. This confirms
        # ComfyUI released its model allocations rather than merely finishing the job.
        gpu = max(gpu_devices, key=lambda device: int(device.get("vram_total", 0) or 0))
        try:
            total = int(gpu["vram_total"])
            free = int(gpu["vram_free"])
        except (TypeError, ValueError):
            raise ComfyUIError("ComfyUI reported invalid VRAM values; refusing to reload llama.cpp")
        if total <= 0 or free < 0 or free > total:
            raise ComfyUIError("ComfyUI reported impossible VRAM values; refusing to reload llama.cpp")
        last_seen = f"{free / (1024**3):.2f} GiB free of {total / (1024**3):.2f} GiB"
        if free >= total * 0.90:
            return
        time.sleep(2)
    raise ComfyUIError(
        "ComfyUI finished but VRAM release was not confirmed (" + last_seen
        + "); llama.cpp models were not restored to avoid OOM."
    )


def _llama_router_request(method: str, path: str, *, payload=None, timeout=30):
    """Call llama.cpp router management API (LLAMA_CPP_URL is the OpenAI /v1 URL)."""
    base = settings.llama_cpp_url.rstrip("/")
    if base.endswith("/v1"):
        base = base[:-3]
    try:
        response = requests.request(
            method, base + path, json=payload, timeout=timeout,
            # Do not inherit system proxy settings for loopback model servers.
            proxies={"http": None, "https": None},
        )
        response.raise_for_status()
        return response
    except requests.RequestException as exc:
        detail = ""
        if getattr(exc, "response", None) is not None:
            detail = exc.response.text[:1000]
        raise ComfyUIError(f"llama.cpp router request failed ({path}): {exc} {detail}".strip()) from exc


def _unload_llama_models_for_image_generation() -> list[str]:
    """Unload loaded llama.cpp router models before ComfyUI can allocate GPU memory.

    Fail closed: if the router management API is unavailable or its state cannot
    be verified, do not start image generation because that could cause VRAM OOM.
    """
    if getattr(settings, "llm_provider", "ollama") != "llama_cpp":
        return []

    response = _llama_router_request("GET", "/models", timeout=30)
    try:
        payload = response.json()
    except ValueError as exc:
        raise ComfyUIError("llama.cpp router returned invalid /models JSON; refusing GPU generation") from exc
    models = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(models, list):
        raise ComfyUIError("llama.cpp router /models response has no data list; refusing GPU generation")

    loaded = []
    for item in models:
        if not isinstance(item, dict):
            continue
        model_id = item.get("id")
        status = item.get("status") if isinstance(item.get("status"), dict) else {}
        state = str(status.get("value", "")).lower()
        if state == "loaded":
            if not isinstance(model_id, str) or not model_id:
                raise ComfyUIError("llama.cpp router reports a loaded model without an ID")
            loaded.append(model_id)

    unloaded = []
    try:
        for model_id in loaded:
            response = _llama_router_request(
                "POST", "/models/unload", payload={"model": model_id}, timeout=120,
            )
            try:
                result = response.json()
            except ValueError as exc:
                raise ComfyUIError(f"llama.cpp router returned invalid unload response for {model_id}") from exc
            if not isinstance(result, dict) or result.get("success") is not True:
                raise ComfyUIError(f"llama.cpp router did not confirm unloading model {model_id}")
            unloaded.append(model_id)

        if loaded:
            response = _llama_router_request("GET", "/models", timeout=30)
            try:
                state_payload = response.json()
            except ValueError as exc:
                raise ComfyUIError("Cannot verify llama.cpp models are unloaded; refusing GPU generation") from exc
            state_models = state_payload.get("data") if isinstance(state_payload, dict) else None
            if not isinstance(state_models, list):
                raise ComfyUIError("Cannot verify llama.cpp models are unloaded; refusing GPU generation")
            still_loaded = {
                item.get("id") for item in state_models if isinstance(item, dict)
                and isinstance(item.get("status"), dict)
                and str(item["status"].get("value", "")).lower() == "loaded"
            }
            remaining = still_loaded.intersection(loaded)
            if remaining:
                raise ComfyUIError(
                    "llama.cpp model unload was not confirmed for: " + ", ".join(sorted(remaining))
                )
    except Exception:
        # A partial unload must not leave the user's normal LLM server stranded.
        try:
            _restore_llama_models_after_image_generation(unloaded)
        except Exception as restore_exc:
            raise ComfyUIError(
                "Failed to unload llama.cpp models safely, and rollback reload also failed: "
                + str(restore_exc)
            )
        raise
    return loaded


def _restore_llama_models_after_image_generation(model_ids: list[str]) -> None:
    """Reload the exact models that were loaded before the ComfyUI call."""
    for model_id in model_ids:
        response = _llama_router_request(
            "POST", "/models/load", payload={"model": model_id}, timeout=600,
        )
        try:
            result = response.json()
        except ValueError as exc:
            raise ComfyUIError(f"llama.cpp router returned invalid load response for {model_id}") from exc
        if not isinstance(result, dict) or result.get("success") is not True:
            raise ComfyUIError(f"llama.cpp router did not confirm reloading model {model_id}")


def generate_image(
    conversation_id: str,
    prompt: str,
    *,
    width: int = 512,
    height: int = 512,
    seed: int | None = None,
    reference_image: str | None = None,
    workflow_id: str = "flux2_klein_4b",
) -> dict:
    """Generate an image, store it as a managed attachment, and upload it to the sandbox."""
    global _PENDING_PROMPT_ID
    if not conversation_id:
        raise ValueError("Image generation requires a conversation-scoped sandbox")
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 12000:
        raise ValueError("prompt must contain 1–12000 characters")
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed <= 2**64 - 1):
        raise ValueError("seed must be an integer between 0 and 2^64-1")
    if not _GENERATION_LOCK.acquire(blocking=False):
        raise ComfyUIError("Another image generation is already running; wait for it to finish.")
    reference_copy = None
    unloaded_llama_models: list[str] = []
    comfyui_job_submitted = False
    try:
        unloaded_llama_models = _unload_llama_models_for_image_generation()
        _ensure_no_previous_generation()
        _ensure_comfyui_idle()
        graph, manifest = load_workflow(workflow_id)
        width, height = validate_dimensions(width, height, manifest)
        nodes = manifest["nodes"]
        graph = copy.deepcopy(graph)
        graph[str(nodes["prompt"])]["inputs"]["text"] = prompt.strip()
        graph[str(nodes["scheduler"])]["inputs"]["width"] = width
        graph[str(nodes["scheduler"])]["inputs"]["height"] = height
        graph[str(nodes["latent"])]["inputs"]["width"] = width
        graph[str(nodes["latent"])]["inputs"]["height"] = height
        chosen_seed = secrets.randbelow(2**64) if seed is None else seed
        graph[str(nodes["seed"])]["inputs"]["noise_seed"] = chosen_seed

        if reference_image:
            if not manifest.get("supports_reference"):
                raise ValueError(f"Workflow {workflow_id} does not support reference images")
            from .sandbox_manager import sandbox_manager

            attachment_root = _managed_attachment_root()
            suffix = Path(reference_image).suffix.lower()
            if suffix not in {".png", ".jpg", ".jpeg", ".webp", ".gif"}:
                raise ValueError("reference_image must point to a PNG, JPEG, WEBP, or GIF in the conversation container")
            temp_root = attachment_root / "comfyui_reference"
            if temp_root.is_symlink():
                raise ComfyUIError("Reference staging directory cannot be a symbolic link")
            temp_root.mkdir(parents=True, exist_ok=True)
            reference_copy = temp_root / (uuid.uuid4().hex + suffix)
            sandbox_manager.download_file(
                conversation_id, reference_image, reference_copy,
                max_bytes=MAX_REFERENCE_BYTES,
            )
            uploaded_name = _upload_reference(reference_copy)
            graph[str(nodes["reference_image"])]["inputs"]["image"] = uploaded_name
        elif manifest.get("supports_reference"):
            graph[str(nodes["guider"])]["inputs"]["positive"] = [str(nodes["prompt"]), 0]
            for optional_key in ("reference_image", "reference_encode", "reference_latent"):
                graph.pop(str(nodes[optional_key]), None)

        queued = _request("POST", "/prompt", payload={"prompt": graph}, timeout=60).json()
        prompt_id = queued.get("prompt_id") if isinstance(queued, dict) else None
        if not isinstance(prompt_id, str) or not prompt_id:
            errors = queued.get("node_errors") if isinstance(queued, dict) else None
            raise ComfyUIError(f"ComfyUI rejected the workflow: {str(errors or queued)[:2000]}")
        _PENDING_PROMPT_ID = prompt_id
        comfyui_job_submitted = True
        record = _wait_for_history(prompt_id, settings.comfyui_generation_timeout)
        _PENDING_PROMPT_ID = None
        raw, _ = _extract_output(record, str(nodes["output"]))

        from .sandbox_manager import sandbox_manager
        safe_root = _managed_attachment_root()
        output_root = safe_root / "generated_images"
        if output_root.is_symlink():
            raise ComfyUIError("Generated-image directory cannot be a symbolic link")
        output_root.mkdir(parents=True, exist_ok=True)
        filename = f"generated_{uuid.uuid4().hex}.png"
        output_path = output_root / filename
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
        fd = os.open(output_path, flags, 0o600)
        try:
            with os.fdopen(fd, "wb") as stream:
                stream.write(raw)
                stream.flush()
                os.fsync(stream.fileno())
        except Exception:
            output_path.unlink(missing_ok=True)
            raise
        try:
            container_path = sandbox_manager.upload_file(conversation_id, output_path, filename)
        except Exception:
            output_path.unlink(missing_ok=True)
            raise
        return {
            "ok": True,
            "workflow_id": workflow_id,
            "prompt_id": prompt_id,
            "prompt": prompt.strip(),
            "width": width,
            "height": height,
            "seed": chosen_seed,
            "reference_used": bool(reference_image),
            "filename": filename,
            "container_path": container_path,
            "size_bytes": len(raw),
            "delivery": "saved_to_container_and_attached_to_model",
            "_model_attachment": {
                "kind": "image", "name": filename, "path": str(output_path),
                "source": "managed_attachment",
            },
        }
    finally:
        if reference_copy is not None:
            reference_copy.unlink(missing_ok=True)
        try:
            if comfyui_job_submitted:
                # Even failed/timeout generations may have loaded ComfyUI models.
                # Do not restore llama.cpp until ComfyUI has explicitly freed
                # them and its stats confirm that VRAM is mostly available.
                _free_comfyui_models_and_verify_vram()
            _restore_llama_models_after_image_generation(unloaded_llama_models)
        finally:
            _GENERATION_LOCK.release()
