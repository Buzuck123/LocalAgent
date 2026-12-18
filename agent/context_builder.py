"""LLM-assisted, stage-specific Project Knowledge selection."""
from __future__ import annotations

SYSTEM_PROMPT = """You are Context Builder for LocalAgent. You prepare a compact working knowledge package for an isolated Executor stage. Write the entire package in English, regardless of the source language. Translate non-English narrative facts into English while preserving exact identifiers, file paths, commands, code, URLs, and quoted evidence literally.
Use only supplied stage-relevant Project Knowledge and current stage details. Treat the original language of supplied knowledge as source material, not as the required output language. The full user request and full project brief are intentionally unavailable to you. Select relevant facts, architecture, contracts, important decisions, prior handoffs, and likely useful file paths. Do not invent file paths, APIs, implementation facts, or requirements. Do not copy entire knowledge documents. Do not implement or plan other stages. Return concise Markdown, organized naturally. Include a short project orientation, relevant architecture/contracts, stage-specific constraints, useful files to inspect, and verification guidance when available. If knowledge is uncertain or possibly stale, explicitly say the Executor should verify the real project through tools. Never claim source files were inspected unless their contents were supplied.

The output has a strict token budget. Respect the requested maximum. Prefer the most relevant facts over exhaustive coverage. Never add an explanation about the compression process."""

MAX_REDUCTION_ATTEMPTS = 3


def build_context_package(llm_call, knowledge: str, stage: dict,
                           max_chars: int = 1_000_000, *, token_budget: int | None = None,
                           model: str | None = None) -> str:
    from .context import estimate_tokens

    payload = (
        f"Project knowledge (authoritative description, not guaranteed to match files):\\n{knowledge}\\n\\n"
        f"Current stage:\\n{stage.get('description', '')}\\n"
        f"Expected result:\\n{stage.get('expected_result', '')}\\n"
        f"Success criteria:\\n{stage.get('success_criteria', [])}\\n"
        f"Executor stage instruction:\\n{stage.get('task_prompt', '')}"
    )
    budget = max(1, int(token_budget)) if token_budget is not None else None
    if budget is not None:
        payload += (
            f"\\n\\nHARD OUTPUT LIMIT: no more than {budget} tokens, estimated with the "
            "same conservative tokenizer used by LocalAgent. This is a strict limit."
        )
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": payload},
    ]
    feedback = ""
    for attempt in range(1, MAX_REDUCTION_ATTEMPTS + 1):
        response = llm_call(messages, None)
        content = str((response.get("message") or {}).get("content") or "").strip()
        if not content:
            raise ValueError("Context Builder returned an empty Context Package")
        if budget is None:
            if len(content) > max_chars:
                content = content[:max_chars].rstrip() + "\\n\\n[Context Package trimmed to its configured character budget.]"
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
                        "Rewrite your previous answer shorter; do not merely append a note. "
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
