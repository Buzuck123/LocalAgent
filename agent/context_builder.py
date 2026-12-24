"""LLM-assisted, stage-specific Project Knowledge selection."""
from __future__ import annotations

SYSTEM_PROMPT = """You are Context Builder for LocalAgent. Prepare a compact, stage-specific reference for an isolated Executor. Write in English, preserving exact identifiers, paths, commands, code, URLs, and literal evidence.
Use only the supplied Project Knowledge and current-stage fields. The full user request and full project brief are intentionally unavailable. Select only project facts that materially help this stage: relevant interfaces, architecture, accepted decisions, and necessary prior-stage handoff facts. Do not expose or reconstruct the overall goal or roadmap.
The stage description, expected result, and task_prompt are supplied separately to the Executor. Do NOT restate, paraphrase, or expand those requirements. Do not repeat the stage checklist, test matrix, or build instructions from task_prompt.
Do not include full prior handoffs. Extract only stable interfaces, integration points, and decisions from earlier accepted stages that this stage actually depends on. Do not include unrelated prior-stage details.
Do not generate a generic file-inspection checklist or ask the Executor to reread the whole project. List a file path only when its specific interface or responsibility is important to this stage, and explain why in a short phrase. Use Serena semantic navigation and diagnostics when source-level facts are needed. Query only the symbols, references, implementations, or diagnostics relevant to this stage; do not perform broad repository scans. Serena results describe current code, while Project Knowledge remains the source of accepted intent and decisions. If they conflict, report the discrepancy as an uncertainty; never update Project Knowledge.
Do not invent file paths, APIs, implementation facts, or requirements. Do not claim source files were inspected unless their contents were supplied. If a fact is uncertain or possibly stale, mark only that fact as needing verification.
Return concise Markdown with at most: a brief project orientation, relevant interfaces/contracts, accepted cross-stage facts, and uncertainties. Prefer compact bullets over prose.
The output has a strict token budget. Respect the requested maximum. Never add an explanation about the compression process."""

MAX_REDUCTION_ATTEMPTS = 3


def _call_builder(llm_call, messages, tool_definitions=None, tool_executor=None):
    """Run a bounded tool-use loop for read-only Serena context discovery."""
    tools = tool_definitions or None
    for _ in range(12):
        response = llm_call(messages, tools)
        assistant = response.get("message") if isinstance(response, dict) else None
        assistant = assistant if isinstance(assistant, dict) else {}
        calls = assistant.get("tool_calls") or []
        if not calls:
            return response
        messages.append({
            "role": "assistant",
            "content": str(assistant.get("content") or ""),
            "tool_calls": calls,
        })
        if not callable(tool_executor):
            raise ValueError("Context Builder requested a tool but no tool executor is available")
        for index, call in enumerate(calls):
            function = call.get("function") if isinstance(call, dict) else {}
            function = function if isinstance(function, dict) else {}
            name = str(function.get("name") or "")
            raw_args = function.get("arguments", {})
            if isinstance(raw_args, str):
                import json
                try:
                    raw_args = json.loads(raw_args)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Context Builder returned invalid arguments for {name}: {exc}") from exc
            if not isinstance(raw_args, dict):
                raise ValueError(f"Context Builder arguments for {name} must be an object")
            result = tool_executor(name, raw_args)
            import json
            messages.append({
                "role": "tool",
                "tool_name": name,
                "tool_call_id": str(call.get("id") or f"context-builder-{index}"),
                "content": json.dumps(result, ensure_ascii=False, default=str),
            })
    raise ValueError("Context Builder exceeded the Serena tool-call limit")


def build_context_package(llm_call, knowledge: str, stage: dict,
                           max_chars: int = 1_000_000, *, token_budget: int | None = None,
                           model: str | None = None, tool_definitions=None,
                           tool_executor=None, serena_instructions: str = "") -> str:
    from .context import estimate_tokens

    payload = (
        f"Project knowledge (authoritative description, not guaranteed to match files):\n{knowledge}\n\n"
        f"Current stage:\n{stage.get('description', '')}\n"
        f"Expected result:\n{stage.get('expected_result', '')}\n"
        f"Success criteria:\n{stage.get('success_criteria', [])}\n"
        f"Executor stage instruction:\n{stage.get('task_prompt', '')}"
    )
    budget = max(1, int(token_budget)) if token_budget is not None else None
    if budget is not None:
        payload += (
            f"\n\nHARD OUTPUT LIMIT: no more than {budget} tokens, estimated with the "
            "same conservative tokenizer used by LocalAgent. This is a strict limit."
        )
    system_prompt = SYSTEM_PROMPT
    if serena_instructions.strip():
        system_prompt += "\\n\\nSerena Instructions Manual (follow its tool usage guidance):\\n" + serena_instructions.strip()
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": payload},
    ]
    feedback = ""
    for attempt in range(1, MAX_REDUCTION_ATTEMPTS + 1):
        response = _call_builder(llm_call, messages, tool_definitions, tool_executor)
        content = str((response.get("message") or {}).get("content") or "").strip()
        if not content:
            if budget is None:
                raise ValueError("Context Builder returned an empty Context Package")
            if attempt < MAX_REDUCTION_ATTEMPTS:
                messages.extend([
                    {"role": "assistant", "content": ""},
                    {
                        "role": "user",
                        "content": (
                            "Your previous Context Package generation was too large to fit the available "
                            "output budget and returned no usable content. Regenerate it from scratch, "
                            f"strictly within a maximum of {budget} tokens. "
                            "Keep only stage-critical project facts, interfaces, contracts, and accepted "
                            "decisions needed by the current Executor stage. Remove background and unrelated "
                            "details. Return the Context Package itself, not an explanation."
                        ),
                    },
                ])
                continue
            raise ValueError(
                "Context Builder returned an empty Context Package after "
                f"{MAX_REDUCTION_ATTEMPTS} attempts (requested output budget: {budget} tokens)"
            )
        if budget is None:
            if len(content) > max_chars:
                content = content[:max_chars].rstrip() + "\n\n[Context Package trimmed to its configured character budget.]"
            return content
        measured = estimate_tokens([{"role": "user", "content": content}], model=model)
        if measured <= budget and len(content) <= max_chars:
            return content
        if attempt < MAX_REDUCTION_ATTEMPTS:
            messages.extend([
                {"role": "assistant", "content": content[:max_chars]},
                {
                    "role": "user",
                    "content": (
                        "Your previous Context Package exceeded the allocated budget. "
                        "Rewrite it shorter; do not merely append a note. "
                        "Preserve stage-critical constraints, decisions, contracts, and exact file paths. "
                        "Remove background details first. Do not repeat the Project Knowledge or stage input. "
                        f"Attempt {attempt + 1}/{MAX_REDUCTION_ATTEMPTS}. "
                        f"Measured size: {measured} tokens and {len(content)} characters; "
                        f"allowed: {budget} tokens and {max_chars} characters."
                    ),
                },
            ])
            feedback = f"{measured} tokens, {len(content)} characters; allowed {budget} tokens"
    raise ValueError(
        f"Context Builder exceeded its {budget}-token budget after "
        f"{MAX_REDUCTION_ATTEMPTS} reduction attempts ({feedback})"
    )
