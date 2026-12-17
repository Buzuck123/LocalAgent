"""LLM-assisted, stage-specific Project Knowledge selection."""
from __future__ import annotations

SYSTEM_PROMPT = """You are Context Builder for LocalAgent. You prepare a compact working knowledge package for an isolated Executor stage.
Use only supplied stage-relevant Project Knowledge and current stage details. The full user request and full project brief are intentionally unavailable to you. Select relevant facts, architecture, contracts, important decisions, prior handoffs, and likely useful file paths. Do not invent file paths, APIs, implementation facts, or requirements. Do not copy entire knowledge documents. Do not implement or plan other stages. Return concise Markdown, organized naturally. Include a short project orientation, relevant architecture/contracts, stage-specific constraints, useful files to inspect, and verification guidance when available. If knowledge is uncertain or possibly stale, explicitly say the Executor should verify the real project through tools. Never claim source files were inspected unless their contents were supplied."""


def build_context_package(llm_call, knowledge: str, stage: dict,
                          max_chars: int = 18_000, *, token_budget: int | None = None, model: str | None = None) -> str:
    payload = (
        f"Project knowledge (authoritative description, not guaranteed to match files):\n{knowledge}\n\n"
        f"Current stage:\n{stage.get('description', '')}\n"
        f"Expected result:\n{stage.get('expected_result', '')}\n"
        f"Success criteria:\n{stage.get('success_criteria', [])}\n"
        f"Executor stage instruction:\n{stage.get('task_prompt', '')}"
    )
    response = llm_call([{"role": "system", "content": SYSTEM_PROMPT},
                         {"role": "user", "content": payload}], None)
    content = str((response.get("message") or {}).get("content") or "").strip()
    if not content:
        raise ValueError("Context Builder returned an empty Context Package")
    if token_budget is not None:
        from .context import estimate_tokens
        content = content[:max(256, min(max_chars, int(token_budget) * 3))]
        while content and estimate_tokens([{"role": "user", "content": content}], model=model) > token_budget:
            new_length = max(1, int(len(content) * 0.85))
            if new_length >= len(content):
                new_length = len(content) - 1
            content = content[:new_length].rstrip()
        if estimate_tokens([{"role": "user", "content": content}], model=model) > token_budget:
            raise ValueError("Context output cannot fit the allocated token budget")
        if not content:
            raise ValueError("Context Package cannot fit the allocated Executor context budget")
    elif len(content) > max_chars:
        content = content[:max_chars].rstrip() + "\n\n[Context Package trimmed to its configured character budget.]"
    return content
