    hidden = {
        "_localagent_internal", "_model_attachment", "operation_id", "process_id",
        "pool", "process_pool", "shell_id", "operation_token", "session", "cursor", "next_cursor", "oldest_cursor",
        "exit_code", "timed_out", "shell_recovered",
    }
    return {key: value for key, value in result.items() if key not in hidden and not key.startswith("_")}


def _model_visible_tool_content(tool_name: str, content: str) -> str:
    try:
        payload = json.loads(content)
    except (TypeError, json.JSONDecodeError):
        return _normalize_terminal_text(content) if tool_name == "terminal" else str(content)
    if tool_name == "terminal":
        if isinstance(payload, dict) and isinstance(payload.get("result"), dict):
            return _model_visible_tool_result(tool_name, payload["result"])
        # Terminal output may itself be valid JSON; keep it as printed text.
        return _normalize_terminal_text(content)
    if not isinstance(payload, dict):
        return str(content)
    if isinstance(payload.get("result"), dict):
        payload["result"] = _model_visible_tool_result(tool_name, payload["result"])
    return json.dumps(payload, ensure_ascii=False, default=str)


def _sanitize_messages_for_ollama(messages: list[dict], tool_definitions=None) -> list[dict]:
    """Strip tool calls not allowed by the active call's catalog and controller-only fields."""
    active_definitions = tool_definitions if isinstance(tool_definitions, list) else TOOL_DEFINITIONS
    schemas = {
        item.get("function", {}).get("name"): item.get("function", {}).get("parameters", {})
        for item in active_definitions
        if isinstance(item, dict) and isinstance(item.get("function"), dict)
    }
    active_names = set(schemas)
    sanitized = []
    for source in messages:
        if not isinstance(source, dict):
            continue
        message = {
            key: value for key, value in source.items()
            if key not in {"_event_id", "_localagent_internal", "operation_id", "process_id", "pool", "process_pool", "shell_id", "cursor"}
        }
        role = message.get("role")
        if role == "assistant" and isinstance(message.get("tool_calls"), list):
            active_calls = []
            for raw_call in message["tool_calls"]:
                if not isinstance(raw_call, dict):
                    continue
                call = dict(raw_call)
                function = dict(call.get("function") or {})
                name = str(function.get("name") or "")
                if name not in active_names:
                    continue
                raw_arguments = function.get("arguments", {})
                if isinstance(raw_arguments, str):
                    try:
                        raw_arguments = json.loads(raw_arguments)
                    except json.JSONDecodeError:
                        continue
                if isinstance(raw_arguments, dict):
                    properties = schemas.get(name, {}).get("properties", {})
                    function["arguments"] = {
                        key: value for key, value in raw_arguments.items()
                        if key in properties
                    }
                call["function"] = function
                active_calls.append(call)
            if active_calls:
                message["tool_calls"] = active_calls
            else:
                message.pop("tool_calls", None)
                if not message.get("content"):
                    message["content"] = (
                        "A previous action from an older checkpoint was recorded. "
                        "Continue using the currently available tools."
                    )
        elif role == "tool":
            name = str(message.get("tool_name") or "")
            content = message.get("content", "")
            if isinstance(content, str):
                try:
                    payload = json.loads(content)
                except json.JSONDecodeError:
                    payload = None
                if (
                    isinstance(payload, dict)
                    and isinstance(payload.get("result"), dict)
                    and "_terminal_text" in payload["result"]
                ):
                    terminal_result = payload["result"]
                    message["content"] = _terminal_receipt_text(
                        terminal_result, payload.get("result_id")
                    )
                elif (
                    isinstance(payload, dict)
                    and isinstance(payload.get("result"), dict)
                    and isinstance(payload.get("ok"), bool)
                ):
                    message["content"] = _model_visible_tool_content(name, content)
                elif name in {"terminal_start", "terminal_poll", "terminal_input", "terminal_interrupt", "terminal_resize"}:
                    message["content"] = "Legacy terminal control result omitted; continue with the current terminal interface."
            if name not in active_names:
                legacy_content = (
                    "Earlier checkpoint result from a retired internal tool interface:\n"
                    + str(message.get("content") or "")
                )
                # A retired tool receipt can immediately follow an assistant
                # message that still contains calls to current tools. Turning
                # the receipt into another assistant message creates an invalid
                # assistant(tool_calls) -> assistant(text) sequence. Preserve the
                # old receipt as annotated text on that same assistant turn.
                if (
                    sanitized
                    and sanitized[-1].get("role") == "assistant"
                    and isinstance(sanitized[-1].get("tool_calls"), list)
                ):
                    previous_content = str(sanitized[-1].get("content") or "").strip()
                    sanitized[-1]["content"] = "\n\n".join(
                        part for part in (previous_content, legacy_content) if part
                    )
                    continue
                message["role"] = "assistant"
                message.pop("tool_name", None)
                message.pop("tool_call_id", None)
                message["content"] = legacy_content
        sanitized.append(message)
    return sanitized


def _sanitize_tool_result_archive_for_model(archive, raw_archive=None):
    """Migrate older raw archives to a model-safe view while retaining originals."""
    safe_archive = {}
    raw_copy = dict(raw_archive) if isinstance(raw_archive, dict) else {}
    active_names = {
        item.get("function", {}).get("name")
        for item in TOOL_DEFINITIONS
        if isinstance(item, dict)
    }
    for result_id, value in (archive.items() if isinstance(archive, dict) else []):
        raw_copy.setdefault(result_id, value)
        try:
            payload = json.loads(value) if isinstance(value, str) else value
        except (TypeError, json.JSONDecodeError):
            safe_archive[result_id] = str(value)
            continue
        if not isinstance(payload, dict):
            safe_archive[result_id] = json.dumps(payload, ensure_ascii=False, default=str)
            continue
        tool_name = str(payload.get("tool_name") or "")
        content = payload.get("content")
        if isinstance(content, str):