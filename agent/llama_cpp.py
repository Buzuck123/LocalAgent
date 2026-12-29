"""OpenAI-compatible llama.cpp server adapter.

The adapter deliberately returns the Ollama-shaped response consumed by the
existing agent loop. Provider-specific HTTP and streaming details stay here.
"""
from __future__ import annotations

import base64
import mimetypes
import json
from pathlib import Path
import threading
import time
import uuid
from urllib.error import HTTPError, URLError
from urllib.request import Request, build_opener, ProxyHandler

from . import db
from .config import settings
from .media_capabilities import model_supports_audio_input


class LlamaCppClient:
    def __init__(self):
        self.base = settings.llama_cpp_url.rstrip("/")
        self.model = settings.llama_cpp_model
        self._request_lock = threading.RLock()
        self._active_lock = threading.RLock()
        self._active_responses: dict[str, object] = {}
        self._recovery_required = False
        # None = not yet determined; False = endpoint explicitly unsupported.
        self._input_token_count_supported: bool | None = None
        self._input_token_count_retry_after = 0.0
        self.last_generation_stats = {
            "active": False, "tokens_per_second": None, "eval_count": 0,
            "eval_duration": 0, "model": self.model,
        }
        self.opener = build_opener(ProxyHandler({}))

    def _url(self, path: str) -> str:
        return self.base + (path if path.startswith("/") else "/" + path)

    def _server_url(self, path: str) -> str:
        # llama.cpp server-native endpoints (/props, /slots) live beside /v1,
        # while OpenAI-compatible endpoints use the configured /v1 base.
        base = self.base[:-3] if self.base.endswith("/v1") else self.base
        return base + (path if path.startswith("/") else "/" + path)

    def _json_request(self, path: str, *, method: str = "GET", payload=None, timeout=None):
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        req = Request(self._url(path), data=data, method=method,
                      headers={"Content-Type": "application/json", "Accept": "application/json"})
        try:
            with self.opener.open(req, timeout=timeout or settings.llama_cpp_timeout) as response:
                raw = response.read()
            return json.loads(raw.decode("utf-8")) if raw else {}
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:2000]
            raise RuntimeError(f"llama.cpp HTTP {exc.code}: {detail}") from exc
        except (URLError, TimeoutError, OSError) as exc:
            raise RuntimeError(f"Cannot connect to llama.cpp at {self.base}: {exc}") from exc

    def cancel_generation(self, task_id: str) -> bool:
        with self._active_lock:
            response = self._active_responses.get(str(task_id))
        if response is None:
            return False
        try:
            response.close()
            return True
        except Exception:
            return False

    @staticmethod
    def _context_size_from_args(args) -> int | None:
        """Read the effective --ctx-size value from a Router model's argv."""
        if not isinstance(args, list):
            return None
        found = None
        for index, raw in enumerate(args):
            value = None
            if raw == "--ctx-size" and index + 1 < len(args):
                value = args[index + 1]
            elif isinstance(raw, str) and raw.startswith("--ctx-size="):
                value = raw.partition("=")[2]
            try:
                parsed = int(value)
            except (TypeError, ValueError):
                continue
            if parsed > 0:
                found = parsed
        return found

    def model_profile(self, model: str | None = None) -> dict:
        """Return the selected Router preset's configured runtime context."""
        name = model or db.get_app_setting("selected_llama_cpp_model", self.model)
        item = None
        try:
            item = next((x for x in self._available_models() if x["name"] == name), None)
        except Exception:
            pass

        runtime_context = item.get("runtime_context_limit") if item else None
        source = "llama_cpp_config_fallback_unconfirmed"
        if runtime_context is not None:
            source = "llama_cpp_router_args"
        elif item is None:
            # /props is safe only when this is a direct llama-server endpoint
            # and no Router model entry exists. On a Router, /props may describe
            # a different currently loaded model than the one being profiled.
            try:
                props = self._server_json_request("/props")
                generation = props.get("default_generation_settings", {}) if isinstance(props, dict) else {}
                value = generation.get("n_ctx") if isinstance(generation, dict) else None
                parsed = int(value)
                if parsed > 0:
                    runtime_context = parsed
                    source = "llama_cpp_runtime_props"
            except Exception:
                pass

        context = int(runtime_context or settings.llama_cpp_context)
        return {
            "model": name,
            "num_ctx": context,
            "runtime_context_limit": context,
            "num_predict": None,
            "source": source,
            "runtime_context_confirmed": runtime_context is not None,
        }

    def _server_json_request(self, path: str, *, timeout=None):
        req = Request(
            self._server_url(path),
            method="GET",
            headers={"Accept": "application/json"},
        )
        try:
            with self.opener.open(req, timeout=timeout or settings.llama_cpp_timeout) as response:
                raw = response.read()
            return json.loads(raw.decode("utf-8")) if raw else {}
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:2000]
            raise RuntimeError(f"llama.cpp HTTP {exc.code}: {detail}") from exc
        except (URLError, TimeoutError, OSError) as exc:
            raise RuntimeError(f"Cannot connect to llama.cpp at {self._server_url(path)}: {exc}") from exc

    def _available_models(self) -> list[dict]:
        payload = self._json_request("/models")
        models = []
        for item in payload.get("data", []) if isinstance(payload, dict) else []:
            if isinstance(item, dict) and isinstance(item.get("id"), str):
                status = item.get("status") if isinstance(item.get("status"), dict) else {}
                models.append({
                    "name": item["id"], "size": None, "modified_at": None,
                    # Router argv contains the preset's effective --ctx-size,
                    # including for models that have not been loaded yet.
                    "runtime_context_limit": self._context_size_from_args(status.get("args")),
                })
        return models

    def models(self) -> dict:
        models = self._available_models()
        names = {item["name"] for item in models}
        selected = db.get_app_setting("selected_llama_cpp_model")
        if selected not in names:
            selected = self.model if self.model in names else (models[0]["name"] if models else "")
            if selected:
                db.set_app_setting("selected_llama_cpp_model", selected)
        return {"models": models, "selected_model": selected}

    def select_model(self, model: str) -> dict:
        name = str(model or "").strip()
        if not name or len(name) > 200:
            raise ValueError("Укажите корректный идентификатор модели llama.cpp")
        available = {item["name"] for item in self._available_models()}
        if name not in available:
            raise ValueError(f"Модель {name!r} не обслуживается текущим llama.cpp сервером")
        db.set_app_setting("selected_llama_cpp_model", name)
        self.model = name
        return {"selected_model": name}

    def status(self) -> dict:
        try:
            from urllib.parse import urlsplit, urlunsplit
            parts = urlsplit(self.base)
            root = urlunsplit((parts.scheme, parts.netloc, parts.path.removesuffix("/v1"), "", ""))
            req = Request(root.rstrip("/") + "/health", headers={"Accept": "application/json"})
            with self.opener.open(req, timeout=10) as response:
                raw = response.read()
            health = json.loads(raw.decode("utf-8")) if raw else {}
            return {"provider": "llama_cpp", "available": True, "health": health}
        except Exception as exc:
            return {"provider": "llama_cpp", "available": False, "error": str(exc)}

    def _recover_after_timeout(self) -> None:
        if not self._recovery_required:
            return
        status = self.status()
        if not status.get("available"):
            raise RuntimeError(
                "llama.cpp did not pass its health check after an interrupted stream; "
                "the previous request was not replayed. Check the server before continuing."
            )
        self._recovery_required = False

    def unload(self) -> dict:
        # llama-server owns model lifetime; it has no Ollama-style unload API.
        return {"ok": True, "unloaded": False,
                "message": "Модель загружена процессом llama-server; остановка выполняется на стороне сервера."}

    @staticmethod
    def _media_parts(attachments: list[dict], text: str, model: str) -> list[dict]:
        """Convert managed media files to OpenAI-compatible content parts."""
        parts: list[dict] = [{"type": "text", "text": text}] if text else []

        def read_managed(path_value: object) -> bytes:
            path = Path(str(path_value or "")).resolve(strict=True)
            if not path.is_file():
                raise ValueError("Мультимодальное вложение не является обычным файлом")
            size = path.stat().st_size
            if size <= 0 or size > 100 * 1024 * 1024:
                raise ValueError("Мультимодальное вложение пустое или превышает 100 МБ")
            return path.read_bytes()

        def add_image(path: str, label: str = "") -> None:
            raw = read_managed(path)
            mime = mimetypes.guess_type(path)[0] or "image/jpeg"
            if mime not in {"image/png", "image/jpeg", "image/webp", "image/gif"}:
                mime = "image/jpeg"
            if label:
                parts.append({"type": "text", "text": label})
            encoded = base64.b64encode(raw).decode("ascii")
            parts.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}"}})

        for attachment in attachments:
            if not isinstance(attachment, dict):
                continue
            kind = str(attachment.get("kind") or "")
            path = str(attachment.get("path") or "")
            name = str(attachment.get("name") or kind or "media")
            if kind == "image":
                add_image(path, f"Прикреплённое изображение: {name}")
            elif kind == "audio":
                if not model_supports_audio_input(model):
                    parts.append({
                        "type": "text",
                        "text": f"Аудиовложение {name} не передано: выбранная модель не поддерживает анализ аудио. Для анализа используй ask_model.",
                    })
                    continue
                raw = read_managed(path)
                encoded = base64.b64encode(raw).decode("ascii")
                parts.append({"type": "text", "text": f"Аудиовложение: {name}. Прослушай и проанализируй звук."})
                parts.append({"type": "input_audio", "input_audio": {"data": encoded, "format": "wav"}})
            elif kind == "video":
                from .attachments import extract_video_frames, extract_video_audio, ATTACHMENT_ROOT
                sampled = extract_video_frames(path, max_frames=60)
                parts.append({"type": "text", "text": f"Видео: {name}, длительность {sampled['duration_seconds']} с. Кадры передаются по порядку с временными метками."})
                root = ATTACHMENT_ROOT.resolve()
                for index, frame in enumerate(sampled.get("frames", []), 1):
                    frame_path = Path(frame["path"]).resolve(strict=True)
                    if frame_path == root or root not in frame_path.parents:
                        raise ValueError("Извлечённый кадр видео находится вне каталога вложений")
                    add_image(str(frame_path), f"Кадр {index}, {frame['timestamp_seconds']:.2f} с")
                audio = extract_video_audio(path, max_seconds=30.0) if model_supports_audio_input(model) else None
                if audio:
                    audio_path = Path(audio["path"]).resolve(strict=True)
                    if audio_path == root or root not in audio_path.parents:
                        raise ValueError("Извлечённая звуковая дорожка находится вне каталога вложений")
                    encoded = base64.b64encode(read_managed(audio_path)).decode("ascii")
                    parts.append({"type": "text", "text": "Звуковая дорожка видео (первые 30 секунд):"})
                    parts.append({"type": "input_audio", "input_audio": {"data": encoded, "format": "wav"}})
        return parts

    @staticmethod
    def _safe_messages(
        messages: list[dict], model: str, tools: list[dict] | None = None,
    ) -> list[dict]:
        from .core import _sanitize_messages_for_ollama, _prepare_messages_for_next_model_turn
        # Diagnostic and other controller-owned calls may use a request-local
        # tool catalog. Sanitize their receipts against that same catalog rather
        # than the main agent's global TOOL_DEFINITIONS.
        sanitized = _prepare_messages_for_next_model_turn(
            _sanitize_messages_for_ollama(messages, tool_definitions=tools)
        )
        output = []
        system_parts: list[str] = []
        pending_call_ids: list[str] = []
        for source in sanitized:
            role = source.get("role")
            if role not in {"system", "user", "assistant", "tool"}:
                continue
            content = source.get("content", "")
            if not isinstance(content, str):
                content = json.dumps(content, ensure_ascii=False, default=str)
            if role == "system":
                if content:
                    system_parts.append(content)
                continue
            item = {"role": role, "content": content}
            if role == "tool":
                call_id = source.get("tool_call_id")
                if not call_id and pending_call_ids:
                    call_id = pending_call_ids.pop(0)
                if not call_id:
                    item = {"role": "user", "content": "[Предыдущий результат инструмента]\n" + content}
                else:
                    item["tool_call_id"] = call_id
            if role == "assistant" and source.get("tool_calls"):
                calls = []
                for call in source["tool_calls"]:
                    fn = call.get("function") or {}
                    args = fn.get("arguments", {})
                    if not isinstance(args, str):
                        args = json.dumps(args, ensure_ascii=False)
                    calls.append({
                        "id": call.get("id") or ("call_" + uuid.uuid4().hex[:20]),
                        "type": "function",
                        "function": {"name": fn.get("name", ""), "arguments": args},
                    })
                if calls:
                    item["tool_calls"] = calls
                    pending_call_ids.extend(str(call["id"]) for call in calls if call.get("id"))
            attachments = source.get("attachments")
            if role == "user" and isinstance(attachments, list) and attachments:
                item["content"] = LlamaCppClient._media_parts(attachments, content, model)
                if output and output[-1].get("role") == "tool":
                    try:
                        prior_receipt = json.loads(output[-1].get("content", ""))
                    except (TypeError, json.JSONDecodeError):
                        prior_receipt = None
                    if isinstance(prior_receipt, dict) and isinstance(prior_receipt.get("result"), dict):
                        prior_receipt["result"]["visual_media_delivery"] = "attached_to_llama_cpp_multimodal_request"
                        note = str(prior_receipt["result"].get("note") or "").strip()
                        prior_receipt["result"]["note"] = (note + " Визуальные вложения передаются следующему запросу через мультимодальный API llama.cpp.").strip()
                        output[-1]["content"] = json.dumps(prior_receipt, ensure_ascii=False, default=str)
            if role == "tool" and source.get("tool_name") == "load_file_for_model":
                try:
                    receipt = json.loads(item["content"])
                except (TypeError, json.JSONDecodeError):
                    receipt = None
                if isinstance(receipt, dict) and isinstance(receipt.get("result"), dict):
                    result = receipt["result"]
                    if result.get("kind") in {"image", "audio", "video"}:
                        if result.get("kind") == "audio" and not model_supports_audio_input(model):
                            result["delivery"] = "not_attached_model_unsupported"
                            result["note"] = "Аудиофайл не передан: выбранная модель не поддерживает анализ аудио. Для анализа используй ask_model."
                        elif result.get("kind") == "video" and not model_supports_audio_input(model):
                            result["delivery"] = "video_frames_only"
                            result["audio_delivery"] = "not_attached_model_unsupported"
                            result["note"] = "Видео будет передано по кадрам без звука; для анализа звуковой дорожки используй ask_model."
                        else:
                            result["delivery"] = "attached_to_llama_cpp_multimodal_request"
                            result["note"] = "Медиафайл будет передан в мультимодальном запросе следующего хода."
                        item["content"] = json.dumps(receipt, ensure_ascii=False, default=str)
            output.append(item)
        if system_parts:
            output.insert(0, {"role": "system", "content": "\n\n".join(system_parts)})
        return output

    @staticmethod
    def _trace_safe_messages(messages: list[dict]) -> list[dict]:
        safe = []
        for message in messages:
            item = dict(message)
            content = item.get("content")
            if isinstance(content, list):
                item["content"] = [
                    ({"type": part.get("type"), "text": part.get("text", "[media payload omitted]")}
                     if part.get("type") == "text" else {"type": part.get("type"), "payload": "[omitted]"})
                    for part in content if isinstance(part, dict)
                ]
            safe.append(item)
        return safe

    def _count_prompt_tokens(self, model: str, messages: list[dict], tools=None, reasoning: bool = True) -> int | None:
        """Ask llama.cpp to count the fully templated chat request with its own tokenizer."""
        if getattr(self, "_input_token_count_supported", None) is False:
            return None
        # A transient server/network failure must not permanently disable the
        # tokenizer endpoint. Avoid hammering an unavailable server on every
        # forecast/request, but automatically retry after a short cooldown.
        retry_after = float(getattr(self, "_input_token_count_retry_after", 0.0) or 0.0)
        if time.monotonic() < retry_after:
            return None
        payload = {"model": model, "messages": messages}
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        if not reasoning:
            payload["reasoning_effort"] = "none"
        try:
            result = self._json_request(
                "/chat/completions/input_tokens",
                method="POST",
                payload=payload,
                timeout=min(float(settings.llama_cpp_timeout), 20.0),
            )
            if not isinstance(result, dict) or "input_tokens" not in result:
                self._input_token_count_retry_after = time.monotonic() + 5.0
                return None
            count = int(result["input_tokens"])
            if count < 0:
                self._input_token_count_retry_after = time.monotonic() + 5.0
                return None
        except Exception as exc:
            # Only an explicit missing/method-not-allowed response proves that
            # this server build does not implement the endpoint. Timeouts,
            # connection errors, 5xx responses and malformed responses are
            # transient/indeterminate and remain eligible for a later retry.
            error = str(exc).lower()
            if "http 404" in error or "http 405" in error:
                self._input_token_count_supported = False
                self._input_token_count_retry_after = 0.0
            else:
                self._input_token_count_retry_after = time.monotonic() + 5.0
            return None
        self._input_token_count_supported = True
        self._input_token_count_retry_after = 0.0
        return count

    def chat(self, messages: list[dict], tools: list[dict] | None = None,
             reasoning: bool = True, model: str | None = None,
             parent_request_id: str | None = None) -> dict:
        # Keep the same serialized request semantics as OllamaClient. In
        # particular, cancel_generation closes the active HTTP response.
        with self._request_lock:
            self._recover_after_timeout()
            selected = model or db.get_app_setting("selected_llama_cpp_model", self.model)
            model_messages = self._safe_messages(messages, selected, tools=tools)
            task_id = _current_task_id()
            from .core import _CURRENT_MODEL_CONTEXT, _CURRENT_MODEL_OVERRIDE
            task_context = _CURRENT_MODEL_CONTEXT.get()
            task_model = _CURRENT_MODEL_OVERRIDE.get()
            # Resolve the selected model's live runtime context for this request.
            # The task ContextVar may be absent in a worker thread or stale when
            # the selected model/runtime allocation differs from the task snapshot.
            profile = self.model_profile(selected)
            profile_context = profile.get("runtime_context_limit") or profile.get("num_ctx")
            try:
                profile_context = int(profile_context)
            except (TypeError, ValueError):
                profile_context = 0
            profile_confirmed = (
                profile.get("runtime_context_confirmed") is True and profile_context > 0
            )
            if profile_confirmed:
                context_limit = profile_context
                # Keep the task-level context in sync only when this is the
                # pinned task model; planner/auxiliary model calls must not
                # overwrite the Executor's context allocation.
                if task_model == selected:
                    _CURRENT_MODEL_CONTEXT.set(context_limit)
            elif task_model == selected and isinstance(task_context, int) and task_context > 0:
                context_limit = task_context
            else:
                context_limit = settings.llama_cpp_context
            from .core import estimate_tokens
            estimated_prompt_tokens = self._count_prompt_tokens(selected, model_messages, tools=tools, reasoning=reasoning)
            prompt_estimate_source = "llama_cpp_exact" if estimated_prompt_tokens is not None else "local_heuristic"
            if estimated_prompt_tokens is None:
                try:
                    budget_messages = list(model_messages)
                    if tools:
                        budget_messages.append({
                            "role": "system",
                            "content": json.dumps(tools, ensure_ascii=False, default=str),
                        })
                    estimated_prompt_tokens = int(estimate_tokens(budget_messages, model=selected))
                except Exception:
                    estimated_prompt_tokens = 0
            # The configured generation budget is half of the allocated context,
            # further bounded by the estimated free context remaining after prompt.
            max_output_tokens = max(
                1,
                min(
                    max(1, int(context_limit) // 2),
                    max(1, int(context_limit) - max(0, estimated_prompt_tokens)),
                ),
            )
            payload = {
                "model": selected,
                "messages": model_messages,
                "stream": True,
                "max_tokens": max_output_tokens,
                "stream_options": {"include_usage": True},
            }
            if tools:
                payload["tools"] = tools
                payload["tool_choice"] = "auto"
            # Preserve the Router's configured reasoning effort for normal calls.
            # A per-request "none" override is used only for explicit fallback calls.
            if not reasoning:
                payload["reasoning_effort"] = "none"

            request_id = uuid.uuid4().hex
            db.record_debug_trace(task_id, "llm_request", {
                "request_id": request_id,
                "parent_request_id": parent_request_id,
                "model": selected,
                "reasoning_requested": bool(reasoning),
                "model_profile": profile,
                "generation_parameters": {
                    "stream": True, "max_tokens": max_output_tokens,
                    "reasoning_effort": "none" if not reasoning else "router_default",
                    "request_options_sent": True,
                },
                "messages": self._trace_safe_messages(model_messages),
                "tools": tools or [],
                "context_estimate": context_limit,
                "context_limit_tokens": context_limit,
                "estimated_prompt_tokens": estimated_prompt_tokens,
                "prompt_estimate_source": prompt_estimate_source,
                "provider": "llama_cpp",
            })
            started = time.monotonic()
            req = Request(self._url("/chat/completions"), data=json.dumps(payload).encode("utf-8"),
                          headers={"Content-Type": "application/json", "Accept": "text/event-stream"})
            message = {"role": "assistant", "content": ""}
            calls: dict[int, dict] = {}
            usage = {}
            finish_reason = None
            response = None
            stream_done = False
            self.last_generation_stats = {
                "active": True, "tokens_per_second": 0.0, "estimated": True,
                "eval_count": 0, "prompt_eval_count": 0,
                "current_prompt_tokens": estimated_prompt_tokens,
                "estimated_prompt_tokens": estimated_prompt_tokens,
                "prompt_estimate_source": prompt_estimate_source,
                "context_used_tokens": estimated_prompt_tokens, "num_ctx": int(context_limit),
                "num_predict": max_output_tokens,
                "model": selected, "started_at": time.time(),
                "request_id": request_id, "parent_request_id": parent_request_id,
            }
            try:
                response = self.opener.open(req, timeout=settings.llama_cpp_timeout)
                if task_id:
                    with self._active_lock:
                        self._active_responses[str(task_id)] = response
                for raw in response:
                    line = raw.decode("utf-8", errors="replace").strip()
                    if not line or line.startswith(":") or not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        stream_done = True
                        break
                    try:
                        chunk = json.loads(data)
                    except json.JSONDecodeError:
                        continue
                    if chunk.get("error"):
                        raise RuntimeError(f"llama.cpp stream error: {str(chunk['error'])[:1500]}")
                    if isinstance(chunk.get("usage"), dict):
                        usage.update(chunk["usage"])
                        prompt_now = int(usage.get("prompt_tokens") or 0)
                        self.last_generation_stats.update({
                            "prompt_eval_count": prompt_now,
                            "current_prompt_tokens": prompt_now,
                        })
                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    choice = choices[0]
                    if choice.get("finish_reason") is not None:
                        finish_reason = str(choice.get("finish_reason"))
                    delta = choice.get("delta") or {}
                    if delta.get("content"):
                        message["content"] += str(delta["content"])
                    reasoning_text = delta.get("reasoning_content") or delta.get("reasoning")
                    if reasoning_text:
                        message.setdefault("thinking", "")
                        message["thinking"] += str(reasoning_text)
                    generated_chars = len(message["content"]) + len(message.get("thinking", ""))
                    elapsed_now = max(0.1, time.monotonic() - started)
                    self.last_generation_stats.update({
                        "active": True, "estimated": True,
                        "tokens_per_second": round((generated_chars / 4) / elapsed_now, 1),
                        "generated_chars": generated_chars,
                        "current_prompt_tokens": int(usage.get("prompt_tokens") or estimated_prompt_tokens),
                        "context_used_tokens": int(usage.get("prompt_tokens") or estimated_prompt_tokens),
                        "elapsed_seconds": round(elapsed_now, 1),
                    })
                    for part in delta.get("tool_calls") or []:
                        index = int(part.get("index", 0))
                        current = calls.setdefault(index, {
                            "id": "", "type": "function",
                            "function": {"name": "", "arguments": ""},
                        })
                        if part.get("id"):
                            current["id"] = part["id"]
                        fn = part.get("function") or {}
                        if fn.get("name"):
                            current["function"]["name"] += fn["name"]
                        if fn.get("arguments"):
                            current["function"]["arguments"] += fn["arguments"]
                if not stream_done:
                    raise RuntimeError("llama.cpp SSE stream ended before the [DONE] marker")
                if calls:
                    normalized = []
                    for index in sorted(calls):
                        call = calls[index]
                        if not call.get("id"):
                            call["id"] = "call_" + uuid.uuid4().hex[:20]
                        try:
                            call["function"]["arguments"] = json.loads(call["function"]["arguments"] or "{}")
                        except json.JSONDecodeError as exc:
                            raise RuntimeError(
                                f"llama.cpp returned malformed tool arguments for {call['function']['name']!r}"
                            ) from exc
                        normalized.append({
                            "id": call["id"],
                            "type": "function",
                            "function": call["function"],
                        })
                    message["tool_calls"] = normalized
                elapsed = max(0.001, time.monotonic() - started)
                completion_tokens = int(usage.get("completion_tokens") or max(0, len(message["content"]) // 4))
                prompt_tokens = int(usage.get("prompt_tokens") or estimated_prompt_tokens)
                estimation_error_tokens = (
                    prompt_tokens - estimated_prompt_tokens
                    if estimated_prompt_tokens is not None and usage.get("prompt_tokens") is not None
                    else None
                )
                estimation_error_ratio = (
                    round(abs(estimation_error_tokens) / max(1, estimated_prompt_tokens), 4)
                    if estimation_error_tokens is not None else None
                )
                self.last_generation_stats = {
                    "active": False, "model": selected, "request_id": request_id,
                    "parent_request_id": parent_request_id,
                    "eval_count": completion_tokens, "prompt_eval_count": prompt_tokens,
                    "tokens_per_second": round(completion_tokens / elapsed, 2) if completion_tokens else None,
                    "elapsed_seconds": round(elapsed, 2), "usage": usage,
                    "finish_reason": finish_reason,
                    "num_ctx": int(context_limit), "num_predict": max_output_tokens,
                    "current_prompt_tokens": prompt_tokens,
                    "estimated_prompt_tokens": estimated_prompt_tokens,
                    "actual_prompt_tokens": int(usage.get("prompt_tokens")) if usage.get("prompt_tokens") is not None else None,
                    "estimation_error_tokens": estimation_error_tokens,
                    "estimation_error_ratio": estimation_error_ratio,
                    "context_limit_tokens": int(context_limit),
                    "prompt_estimate_source": prompt_estimate_source,
                    "context_used_tokens": prompt_tokens,
                    "prompt_tokens_per_second": None,
                }
                result = {
                    "model": selected, "message": message,
                    "eval_count": completion_tokens, "prompt_eval_count": prompt_tokens,
                    "estimated_prompt_tokens": estimated_prompt_tokens,
                    "actual_prompt_tokens": int(usage.get("prompt_tokens")) if usage.get("prompt_tokens") is not None else None,
                    "estimation_error_tokens": estimation_error_tokens,
                    "estimation_error_ratio": estimation_error_ratio,
                    "context_limit_tokens": int(context_limit),
                    "prompt_estimate_source": prompt_estimate_source,
                    "eval_duration": int(elapsed * 1_000_000_000),
                    "prompt_eval_duration": 0, "done": True,
                    "num_predict": max_output_tokens,
                    "finish_reason": finish_reason,
                }
                db.record_debug_trace(task_id, "llm_response", {
                    "request_id": request_id,
                    "parent_request_id": parent_request_id,
                    "model": selected, "message": message,
                    "usage": usage,
                    "context_limit_tokens": int(context_limit),
                    "estimated_prompt_tokens": estimated_prompt_tokens,
                    "actual_prompt_tokens": int(usage.get("prompt_tokens")) if usage.get("prompt_tokens") is not None else None,
                    "estimation_error_tokens": estimation_error_tokens,
                    "estimation_error_ratio": estimation_error_ratio,
                    "prompt_estimate_source": prompt_estimate_source,
                    "finish_reason": finish_reason, "provider": "llama_cpp",
                })
                if message.get("thinking") and db._debug_setting_enabled(
                    "debug_llm_trace", getattr(settings, "debug_llm_trace", False)
                ) and db._debug_setting_enabled(
                    "debug_llm_thinking", getattr(settings, "debug_llm_thinking", False)
                ):
                    db.record_debug_trace(task_id, "llm_thinking", {
                        "request_id": request_id,
                        "parent_request_id": parent_request_id,
                        "model": selected, "thinking": message["thinking"], "provider": "llama_cpp",
                    }, thinking=True)
                return result
            except HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")[:2000]
                self.last_generation_stats = {"active": False, "error": detail, "model": selected,
                                               "request_id": request_id, "parent_request_id": parent_request_id}
                db.record_debug_trace(task_id, "llm_error", {
                    "request_id": request_id, "parent_request_id": parent_request_id,
                    "model": selected, "error_type": type(exc).__name__,
                    "error": detail, "provider": "llama_cpp",
                })
                raise RuntimeError(f"llama.cpp HTTP {exc.code}: {detail}") from exc
            except (URLError, TimeoutError, OSError) as exc:
                self.last_generation_stats = {"active": False, "error": str(exc), "model": selected,
                                               "request_id": request_id, "parent_request_id": parent_request_id}
                db.record_debug_trace(task_id, "llm_error", {
                    "request_id": request_id, "parent_request_id": parent_request_id,
                    "model": selected, "error_type": type(exc).__name__,
                    "error": str(exc)[:2000], "provider": "llama_cpp",
                })
                if response is not None:
                    self._recovery_required = True
                raise RuntimeError(f"llama.cpp request failed: {exc}") from exc
            except Exception as exc:
                self.last_generation_stats = {"active": False, "error": str(exc)[:2000], "model": selected,
                                               "request_id": request_id, "parent_request_id": parent_request_id}
                db.record_debug_trace(task_id, "llm_error", {
                    "request_id": request_id, "parent_request_id": parent_request_id,
                    "model": selected, "error_type": type(exc).__name__,
                    "error": str(exc)[:2000], "provider": "llama_cpp",
                })
                if response is not None and not isinstance(exc, HTTPError):
                    self._recovery_required = True
                raise
            finally:
                if task_id:
                    with self._active_lock:
                        if self._active_responses.get(str(task_id)) is response:
                            self._active_responses.pop(str(task_id), None)
                if response is not None:
                    try:
                        response.close()
                    except Exception:
                        pass


def _current_task_id():
    # Import lazily to avoid the core <-> provider module import cycle.
    from .core import _CURRENT_MODEL_TASK_ID
    return _CURRENT_MODEL_TASK_ID.get()
