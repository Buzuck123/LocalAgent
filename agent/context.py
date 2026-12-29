"""Bounded working-context management for long-running agent tasks.

The checkpoint keeps the archived transcript for diagnostics; only the compacted
working message list is sent to the LLM. Compaction is called at safe loop
boundaries, never while a tool call is awaiting its result.
"""
from __future__ import annotations

import json
import re
import uuid
import hashlib
from typing import Any, Callable

CONTEXT_SUMMARY_MARKER = "[LOCAL_AGENT_CONTEXT_SUMMARY]"
PLAN_CONTEXT_MARKER = "[LOCAL_AGENT_PLAN_CONTEXT]"


def ensure_event_ids(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Assign a stable identity to every non-system message in the current event stream."""
    for message in messages:
        if not isinstance(message, dict) or message.get("role") == "system":
            continue
        if not isinstance(message.get("_event_id"), str) or not message["_event_id"]:
            message["_event_id"] = uuid.uuid4().hex
    return messages


def append_event_archive(event_archive: list[dict[str, Any]], messages: list[dict[str, Any]], *, scope_id: str | None = None) -> int:
    """Append immutable message versions to the event log, preserving explicit event identity."""
    known_versions = {
        (item.get("scope_id"), item.get("event_id"), item.get("version_hash"))
        for item in event_archive if isinstance(item, dict) and item.get("type") == "message"
    }
    added = 0
    ensure_event_ids(messages)
    for message in messages:
        if not isinstance(message, dict) or message.get("role") == "system":
            continue
        event_id = str(message["_event_id"])
        serialized = json.dumps(message, ensure_ascii=False, sort_keys=True, default=str)
        version_hash = hashlib.sha256(serialized.encode("utf-8")).hexdigest()
        key = (scope_id, event_id, version_hash)
        if key in known_versions:
            continue
        event_archive.append({
            "archive_id": uuid.uuid4().hex,
            "type": "message",
            "scope_id": scope_id,
            "event_id": event_id,
            "version_hash": version_hash,
            "message": json.loads(serialized),
        })
        known_versions.add(key)
        added += 1
    return added


def latest_archived_messages(event_archive: list[dict[str, Any]], *, scope_id: str | None = None) -> list[dict[str, Any]]:
    """Return the latest immutable version of each source event for summarization."""
    latest: dict[str, dict[str, Any]] = {}
    for item in event_archive or []:
        if (not isinstance(item, dict) or item.get("type") != "message"
                or item.get("scope_id") != scope_id):
            continue
        event_id = item.get("event_id")
        message = item.get("message")
        if isinstance(event_id, str) and isinstance(message, dict):
            latest[event_id] = dict(message)
    return list(latest.values())


def append_condensation_event(event_archive: list[dict[str, Any]], forgotten_event_ids: list[str],
                              summary: str, summary_offset: int, *, scope_id: str | None = None) -> dict[str, Any]:
    """Record an OpenHands-style condensation event without deleting source events."""
    event = {
        "archive_id": uuid.uuid4().hex,
        "type": "condensation",
        "scope_id": scope_id,
        "forgotten_event_ids": list(dict.fromkeys(str(item) for item in forgotten_event_ids if item)),
        "summary": str(summary or ""),
        "summary_offset": max(0, int(summary_offset)),
    }
    event_archive.append(event)
    return event

def validate_event_archive(event_archive: list[dict[str, Any]]) -> bool:
    """Validate immutable event versions and condensation references without mutating data."""
    if not isinstance(event_archive, list):
        raise ValueError("event_archive должен быть списком")

    archive_ids: dict[str, tuple[int, str | None, str]] = {}
    message_refs: dict[tuple[str | None, str], int] = {}
    version_refs: set[tuple[str | None, str, str]] = set()

    for index, item in enumerate(event_archive):
        if not isinstance(item, dict):
            raise ValueError(f"event_archive[{index}] должен быть объектом")
        archive_id = item.get("archive_id")
        if not isinstance(archive_id, str) or not archive_id:
            raise ValueError(f"event_archive[{index}] не содержит archive_id")
        if archive_id in archive_ids:
            raise ValueError(f"Дублируется archive_id: {archive_id}")
        scope_id = item.get("scope_id")
        if scope_id is not None and not isinstance(scope_id, str):
            raise ValueError(f"Некорректный scope_id в archive entry {archive_id}")
        entry_type = item.get("type")
        archive_ids[archive_id] = (index, scope_id, entry_type)

        if entry_type == "message":
            event_id = item.get("event_id")
            message = item.get("message")
            if not isinstance(event_id, str) or not event_id:
                raise ValueError(f"Message archive entry {archive_id} не содержит event_id")
            if not isinstance(message, dict) or message.get("_event_id") != event_id:
                raise ValueError(f"Message archive entry {archive_id} содержит несовпадающий event_id")
            if message.get("role") == "system":
                raise ValueError(f"System message не должен находиться в event archive: {archive_id}")
            serialized = json.dumps(message, ensure_ascii=False, sort_keys=True, default=str)
            expected_hash = hashlib.sha256(serialized.encode("utf-8")).hexdigest()
            if item.get("version_hash") != expected_hash:
                raise ValueError(f"Нарушена целостность message archive entry {archive_id}")
            message_key = (scope_id, event_id)
            message_refs.setdefault(message_key, index)
            version_key = (scope_id, event_id, expected_hash)
            if version_key in version_refs:
                raise ValueError(f"Дублируется версия события {event_id} в scope {scope_id!r}")
            version_refs.add(version_key)
        elif entry_type == "condensation":
            forgotten = item.get("forgotten_event_ids")
            if not isinstance(forgotten, list) or any(not isinstance(ref, str) or not ref for ref in forgotten):
                raise ValueError(f"Некорректный список forgotten_event_ids в {archive_id}")
            if not isinstance(item.get("summary"), str):
                raise ValueError(f"Некорректная summary в condensation {archive_id}")
            if isinstance(item.get("summary_offset"), bool) or item.get("summary_offset") != index:
                raise ValueError(f"Некорректный summary_offset в condensation {archive_id}")
        else:
            raise ValueError(f"Неизвестный тип event archive entry: {entry_type!r}")

    for index, item in enumerate(event_archive):
        if item.get("type") != "condensation":
            continue
        scope_id = item.get("scope_id")
        for reference in item["forgotten_event_ids"]:
            message_index = message_refs.get((scope_id, reference))
            archive_ref = archive_ids.get(reference)
            condensation_index = (
                archive_ref[0] if archive_ref is not None and archive_ref[1] == scope_id
                and archive_ref[2] == "condensation" else None
            )
            referenced_index = message_index if message_index is not None else condensation_index
            if referenced_index is None or referenced_index >= index:
                raise ValueError(
                    f"Condensation {item['archive_id']} ссылается на отсутствующее, "
                    f"чужое или будущее событие {reference}"
                )
    return True


def calculate_recent_interaction_count(messages: list[dict[str, Any]], context_limit: int,
                                        compaction_threshold: float, model: str | None = None,
                                        response_reserve_tokens: int = 0,
                                        recent_fraction: float = 0.25) -> tuple[int, int]:
    """Choose the recent uncompressed tail by token cost, not by a fixed interaction count."""
    units = _interaction_units([
        message for message in messages
        if isinstance(message, dict) and message.get("role") != "system"
        and not _is_protected_user_message(message)
    ])
    usable = max(0, int(context_limit * compaction_threshold) - max(0, int(response_reserve_tokens)))
    budget = min(usable, max(256, int(usable * min(0.40, max(0.05, recent_fraction))))) if usable else 0
    kept = 0
    used = 0
    for unit in reversed(units):
        cost = estimate_tokens(unit, model=model)
        for message in unit:
            attachments = message.get("attachments", []) if isinstance(message, dict) else []
            for attachment in attachments if isinstance(attachments, list) else []:
                if not isinstance(attachment, dict):
                    continue
                kind = str(attachment.get("kind") or "").lower()
                cost += 1120 if kind == "image" else 3000 if kind in {"audio", "video"} else 0
            content = message.get("content") if isinstance(message, dict) else None
            if not attachments and isinstance(content, list):
                for part in content:
                    if not isinstance(part, dict):
                        continue
                    part_type = str(part.get("type") or "").lower()
                    cost += 1120 if part_type in {"image", "image_url", "input_image"} else 3000 if part_type in {"audio", "input_audio", "video"} else 0
        if used + cost > budget:
            break
        used += cost
        kept += 1
    return kept, budget


def deduplicate_event_ids(messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """Deduplicate stable events, preferring the newest representation for an ID.

    Newest wins so a restored full tool result can replace its compact receipt.
    Text equality is never used as identity; identical independent user messages
    remain distinct. Exact duplicate system instructions collapse to the first.
    """
    last_index: dict[str, int] = {}
    for index, message in enumerate(messages):
        if not isinstance(message, dict) or message.get("role") == "system":
            continue
        event_id = message.get("_event_id")
        if isinstance(event_id, str) and event_id:
            last_index[event_id] = index
    result = []
    seen_system: set[str] = set()
    removed = 0
    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            result.append(message)
            continue
        if message.get("role") == "system":
            content = message.get("content")
            if isinstance(content, str) and content in seen_system:
                removed += 1
                continue
            if isinstance(content, str):
                seen_system.add(content)
            result.append(message)
            continue
        event_id = message.get("_event_id")
        if isinstance(event_id, str) and event_id and last_index.get(event_id) != index:
            removed += 1
            continue
        result.append(message)
    return result, removed


def estimate_tokens(messages: list[dict[str, Any]], model: str | None = None,
                    tokenizer: Callable[[str], int] | None = None) -> int:
    """Estimate model context size; use an injected tokenizer when available.

    Ollama does not expose a universal tokenizer endpoint for arbitrary tags.
    The fallback is conservative and family-aware, with a CJK adjustment rather
    than assuming every character costs exactly one third of a token.
    """
    text_parts = []
    overhead = 0

    def textual_content(value: Any) -> str:
        # OpenAI multimodal content is a list of typed parts. Include text parts
        # only; image/audio payloads (often large base64 strings) are accounted
        # for separately by the media estimator and are not ordinary text.
        if isinstance(value, str):
            return value
        if isinstance(value, list):
            parts = []
            for part in value:
                if not isinstance(part, dict):
                    continue
                part_type = str(part.get("type") or "").lower()
                if part_type in {"text", "input_text"}:
                    text_value = part.get("text")
                    if isinstance(text_value, str):
                        parts.append(text_value)
            return "\n".join(parts)
        if isinstance(value, dict):
            # Some providers wrap text in a single typed object.
            if str(value.get("type") or "").lower() in {"text", "input_text"}:
                return str(value.get("text") or "")
            return ""
        return ""

    for message in messages:
        if not isinstance(message, dict):
            continue
        text_parts.append(textual_content(message.get("content", "")))
        tool_calls = message.get("tool_calls")
        if tool_calls:
            text_parts.append(json.dumps(tool_calls, ensure_ascii=False, default=str))
        overhead += 32
    text = "\n".join(text_parts)
    if tokenizer is not None:
        try:
            return max(1, int(tokenizer(text)) + overhead)
        except Exception:
            pass
    try:
        import tiktoken
        if model:
            try:
                encoding = tiktoken.encoding_for_model(model)
                return max(1, len(encoding.encode(text)) + overhead)
            except Exception:
                pass
    except ImportError:
        pass
    # Model-family names do not identify a tokenizer. In particular, the old
    # 3 chars/token rule materially undercounted Cyrillic prompts. Use a
    # deliberately conservative script-aware fallback until a provider-specific
    # tokenizer is injected; this is a budget guard, not an exact token count.
    cjk = sum(1 for ch in text if "\u3400" <= ch <= "\u9fff" or "\u3040" <= ch <= "\u30ff" or "\uac00" <= ch <= "\ud7af")
    cyrillic = sum(1 for ch in text if "\u0400" <= ch <= "\u052f")
    remaining = max(0, len(text) - cjk - cyrillic)
    estimated = remaining / 2.7 + cyrillic / 1.8 + cjk / 1.3
    return max(1, int(estimated * 1.15) + overhead)


def context_growth_forecast(messages: list[dict[str, Any]], num_ctx: int, *,
                            expected_output_tokens: int | None = None,
                            model: str | None = None,
                            exact_counter: Callable[[list[dict[str, Any]]], int | None] | None = None,
                            fallback_additional_tokens: int = 0) -> dict[str, Any]:
    """Return current and projected context usage without mutating history.

    Use a provider-native counter when supplied; fall back to the conservative
    local estimator when the provider endpoint is unavailable.
    """
    limit = max(1, int(num_ctx or 1))
    current = None
    estimate_kind = "conservative_script_aware_heuristic"
    if exact_counter is not None:
        try:
            exact = exact_counter(messages)
            if exact is not None and int(exact) >= 0:
                current = int(exact)
                estimate_kind = "provider_exact"
        except Exception:
            pass
    if current is None:
        current = estimate_tokens(messages, model=model)
        try:
            current += max(0, int(fallback_additional_tokens or 0))
        except (TypeError, ValueError):
            pass
    recent_tool_chars = [
        len(str(m.get("content", ""))) for m in messages[-8:]
        if isinstance(m, dict) and m.get("role") == "tool"
    ]
    observed_growth = int(sum(recent_tool_chars[-3:]) / 3 / 3) if recent_tool_chars else 0
    response_reserve = max(0, int(expected_output_tokens or 0))
    expected = response_reserve + observed_growth
    projected = current + expected
    return {
        "model": model,
        "estimated_tokens": current,
        "context_limit": limit,
        "usage_ratio": round(current / limit, 4),
        "observed_next_input_tokens": observed_growth,
        "response_reserve_tokens": response_reserve,
        "expected_growth_tokens": expected,
        "projected_tokens": projected,
        "projected_ratio": round(projected / limit, 4),
        "estimate_kind": estimate_kind,
    }




def _short(value: Any, limit: int = 500) -> str:
    if not isinstance(value, str):
        value = json.dumps(value, ensure_ascii=False, default=str)
    value = " ".join(value.split())
    if len(value) > limit:
        return value[: limit - 30] + " …[truncated]… " + value[-15:]
    return value


def _message_summary(message: dict[str, Any]) -> list[str]:
    role = message.get("role")
    if role == "system":
        return []
    if role == "user":
        is_tool_media = str(message.get("_event_id") or "").startswith("tool-operation:")
        label = "Tool media result" if is_tool_media else "User message (preserved as conversation evidence)"
        rows = [label + ": " + _short(message.get("content", ""), 1600 if not is_tool_media else 500)]
        attachments = message.get("attachments", [])
        if isinstance(attachments, list) and attachments:
            refs = []
            for item in attachments[:8]:
                if not isinstance(item, dict):
                    continue
                refs.append({key: item.get(key) for key in ("name", "kind", "path", "source") if item.get(key) is not None})
            if refs:
                rows.append(("Tool result attachments: " if is_tool_media else "User message attachments: ") + _short(refs, 600))
        return rows
    if role == "assistant" and message.get("tool_calls"):
        rows = []
        for call in message.get("tool_calls", [])[:4]:
            fn = call.get("function", {}) if isinstance(call, dict) else {}
            rows.append("Tool call: " + _short({
                "name": fn.get("name"), "arguments": fn.get("arguments")
            }, 350))
        return rows
    if role == "tool":
        internal = message.get("_localagent_internal")
        internal_rows = []
        if isinstance(internal, dict):
            private_facts = {
                key: internal.get(key) for key in
                ("_terminal_command", "result_id", "state", "timed_out", "interrupted",
                 "duration_seconds", "shell_state", "output_truncated")
                if internal.get(key) is not None
            }
            if private_facts:
                internal_rows.append(
                    f"Terminal metadata (not part of displayed output): {_short(private_facts, 500)}"
                )
        raw = str(message.get("content", ""))
        try:
            parsed = json.loads(raw)
        except (TypeError, json.JSONDecodeError):
            parsed = raw
        if isinstance(parsed, dict):
            result_id = parsed.get("result_id")
            ref = f" [result_id={result_id}]" if result_id else ""
            error = parsed.get("error")
            if error:
                return internal_rows + [f"Tool error {message.get('tool_name', '?')}{ref}: {_short(error, 400)}"]
            result = parsed.get("result", parsed)
            if isinstance(result, dict):
                useful = {k: result[k] for k in (
                    "path", "source", "destination", "deleted", "exit_code", "timed_out",
                    "stdout", "stderr", "stdout_artifact", "stderr_artifact",
                    "stdout_truncated", "stderr_truncated", "stdout_capture_truncated",
                    "stderr_capture_truncated", "stdout_total_bytes", "stderr_total_bytes",
                    "output_dir", "error", "entries", "content",
                    "bytes_written", "acceptance_proof", "agent_diagnosis"
                ) if k in result}
                if not useful:
                    useful = result
                return internal_rows + [f"Tool result {message.get('tool_name', '?')}{ref}: {_short(useful, 500)}"]
            return internal_rows + [f"Tool result {message.get('tool_name', '?')}{ref}: {_short(parsed, 400)}"]
        return internal_rows + [f"Tool result {message.get('tool_name', '?')}: {_short(parsed, 400)}"]
    # Free-form assistant prose is deliberately not promoted into durable facts or
    # instructions. The current plan and controller state are re-injected separately;
    # tool calls/results and user messages are the reliable execution record.
    return []


def compact_tool_output(text: str, max_chars: int, mode: str = "unknown") -> str:
    """Keep diagnostically useful lines from large output; the full version is archived."""
    value = str(text or "").replace("\r\n", "\n")
    limit = max(0, int(max_chars))
    if len(value) <= limit:
        return value
    if limit < 300:
        return value[:limit] + "\n[output truncated; the full result is available through get_tool_result]"
    lines = value.splitlines()
    patterns = r"(?i)(error|fatal|failed|failure|exception|traceback|warning|ошибк|сбой|не удалось|предупрежден|успешно|success|installed|already satisfied|built target|build complete|passed|skipped|collected|tests? ran|итог|завершен|exit code|https?://|title|url|snippet|search result)"
    important, seen = [], set()
    for index, line in enumerate(lines):
        if re.search(patterns, line):
            key = line.strip()
            if key and key not in seen:
                important.append((index, key))
                seen.add(key)
    marker = "\n...[middle section omitted; the full result is available through get_tool_result]...\n"
    head_budget = max(100, int(limit * (0.25 if mode == "install" else 0.30)))
    tail_budget = max(100, int(limit * 0.20))
    head, tail = value[:head_budget], value[-tail_budget:]
    remaining = max(0, limit - len(head) - len(tail) - len(marker))
    selected = []
    for _, line in important:
        if line in head or line in tail or len(line) + 1 > remaining:
            continue
        selected.append(line)
        remaining -= len(line) + 1
    middle = "\n".join(selected)
    result = head.rstrip() + marker + (middle + "\n" if middle else "") + tail.lstrip()
    return result if len(result) <= limit else result[:limit - 80].rstrip() + "\n...[truncated]..."


def _is_protected_user_message(message: dict[str, Any]) -> bool:
    """Protect real task-user messages, but keep tool-generated media with its receipt."""
    return (message.get("role") == "user"
            and not str(message.get("_event_id") or "").startswith("tool-operation:"))


def _interaction_units(messages: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Group assistant tool calls with their result(s) into indivisible units."""
    units: list[list[dict[str, Any]]] = []
    index = 0
    while index < len(messages):
        message = messages[index]
        unit = [message]
        if isinstance(message, dict) and message.get("role") == "assistant" and message.get("tool_calls"):
            index += 1
            while index < len(messages):
                candidate = messages[index]
                if not isinstance(candidate, dict):
                    break
                if candidate.get("role") == "tool" or (
                    candidate.get("role") == "user"
                    and str(candidate.get("_event_id") or "").startswith("tool-operation:")
                ):
                    unit.append(candidate)
                    index += 1
                    continue
                break
            units.append(unit)
            continue
        units.append(unit)
        index += 1
    return units


def compact_messages(
    messages: list[dict[str, Any]],
    *,
    goal: str,
    previous_summary: str = "",
    keep_recent: int = 0,
    max_summary_chars: int = 24000,
    prior_event_messages: list[dict[str, Any]] | None = None,
    goal_event_id: str | None = None,
    keep_recent_tool_results: int = 0,
) -> tuple[list[dict[str, Any]], str, list[dict[str, Any]]]:
    """Compact old non-user interactions; preserve current-task user messages verbatim.

    keep_recent counts logical interactions. An assistant tool call and its result(s)
    are indivisible and are never split across the compacted/retained boundary.
    """
    ensure_event_ids(messages)
    messages, _ = deduplicate_event_ids(messages)
    system_messages = [
        dict(m) for m in messages if isinstance(m, dict) and m.get("role") == "system"
        and not str(m.get("content", "")).startswith((CONTEXT_SUMMARY_MARKER, PLAN_CONTEXT_MARKER))
    ]
    non_system = [
        dict(m) for m in messages if isinstance(m, dict) and m.get("role") != "system"
    ]
    goal_message = None
    goal_index = None
    for index, message in enumerate(non_system):
        if _is_protected_user_message(message) and goal_event_id and message.get("_event_id") == goal_event_id:
            goal_message, goal_index = dict(message), index
            break
    if goal_message is None:
        for index, message in enumerate(non_system):
            if _is_protected_user_message(message) and message.get("content") == goal:
                goal_message, goal_index = dict(message), index
                break
    if goal_message is None and goal:
        # Planner-Executor stage prompts are structured JSON user messages; the
        # stage instruction is embedded in the JSON rather than equal to goal.
        for index, message in enumerate(non_system):
            if _is_protected_user_message(message) and str(goal) in str(message.get("content") or ""):
                goal_message, goal_index = dict(message), index
                break
    if goal_message is None:
        goal_message = {"role": "user", "content": str(goal or "")}
        ensure_event_ids([goal_message])
    elif goal_index is not None:
        non_system.pop(goal_index)

    eligible = [m for m in non_system if not _is_protected_user_message(m)]
    units = _interaction_units(eligible)
    keep_count = max(0, int(keep_recent))
    # Retain the requested number of newest tool results verbatim. A result and
    # its originating assistant tool-call stay together as one indivisible unit.
    tool_result_target = max(0, int(keep_recent_tool_results))
    retained_unit_indexes = set(range(max(0, len(units) - keep_count), len(units))) if keep_count else set()
    remaining_results = tool_result_target
    for unit_index in range(len(units) - 1, -1, -1):
        unit = units[unit_index]
        result_count = sum(
            1 for item in unit
            if isinstance(item, dict) and item.get("role") == "tool"
        )
        if result_count and remaining_results > 0:
            retained_unit_indexes.add(unit_index)
            remaining_results -= result_count
        if remaining_results <= 0:
            break

    archived_units = [unit for index, unit in enumerate(units) if index not in retained_unit_indexes]
    recent_units = [unit for index, unit in enumerate(units) if index in retained_unit_indexes]
    archived = [m for unit in archived_units for m in unit]
    retained_ids = {
        m.get("_event_id") for unit in recent_units for m in unit
        if isinstance(m, dict) and m.get("_event_id")
    }
    # Real user messages remain protected; tool-generated media follows its tool interaction.
    recent = [m for m in non_system if _is_protected_user_message(m) or m.get("_event_id") in retained_ids]

    prior = [dict(m) for m in (prior_event_messages or []) if isinstance(m, dict)]
    prior = [m for m in prior if not _is_protected_user_message(m)]
    factual_history = prior + archived
    ensure_event_ids(factual_history)
    factual_history, _ = deduplicate_event_ids(factual_history)
    if goal_event_id:
        factual_history = [m for m in factual_history if m.get("_event_id") != goal_event_id]
    else:
        factual_history = [m for m in factual_history if not (
            _is_protected_user_message(m) and m.get("content") == goal
        )]
    history_lines: list[str] = []
    # The archive is append-only, but the working summary is the only historical
    # context the model sees after compaction. Never discard the oldest events by
    # count or truncate the beginning of the factual projection to meet a size
    # target: doing so silently loses early decisions, paths, errors and results.
    for message in factual_history:
        history_lines.extend(_message_summary(message))
    deduped = []
    seen_lines: set[str] = set()
    for line in history_lines:
        if line and line not in seen_lines:
            deduped.append(line)
            seen_lines.add(line)
    summary_parts = [
        "[LOCAL_AGENT_CONTEXT_SUMMARY_V3]",
        "The original request and all user messages for this task are stored separately and in full. The following is the complete deterministic factual projection of archived interactions. Use it as source material for a concise working-state summary, prioritizing important decisions, constraints, paths, identifiers, outcomes, and unresolved work:",
        *deduped,
    ]
    # max_summary_chars is intentionally a soft target. A hard character cap
    # would silently erase facts while their event IDs were marked forgotten.
    summary = "\n".join(summary_parts)
    summary_message = {"role": "system", "content": CONTEXT_SUMMARY_MARKER + "\n" + summary}
    working = ([system_messages[0], summary_message, *system_messages[1:], goal_message, *recent]
               if system_messages else [summary_message, goal_message, *recent])
    return working, summary, archived


def retrieve_tool_result_fragment(archive: dict[str, str], result_id: str, start: int = 0, length: int = 1_000_000) -> dict[str, Any]:
    """Return a bounded fragment from an archived raw tool result."""
    if not isinstance(result_id, str) or not result_id.strip():
        return {"ok": False, "error": "result_id must be a non-empty string"}
    if not isinstance(archive, dict) or result_id not in archive:
        return {"ok": False, "error": f"Archived tool result not found: {result_id}"}
    if isinstance(start, bool) or not isinstance(start, int) or start < 0:
        return {"ok": False, "error": "start must be a non-negative integer"}
    if isinstance(length, bool) or not isinstance(length, int) or length < 1:
        return {"ok": False, "error": "length must be a positive integer"}
    # The caller controls chunk size; preserve exact offset semantics without a hidden cap.
    raw = archive[result_id]
    if not isinstance(raw, str):
        raw = json.dumps(raw, ensure_ascii=False, default=str)
    start = min(start, len(raw))
    end = min(len(raw), start + length)
    return {
        "ok": True,
        "result_id": result_id,
        "start": start,
        "end": end,
        "total_chars": len(raw),
        "has_more": end < len(raw),
        "next_start": end if end < len(raw) else None,
        "content": raw[start:end],
    }
