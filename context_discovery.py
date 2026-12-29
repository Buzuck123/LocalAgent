"""On-demand knowledge lookup isolated from the Executor conversation."""
from __future__ import annotations

SYSTEM_PROMPT = """You are LocalAgent Context Discovery. Answer one Executor question using the supplied Project Knowledge and accepted handoffs. Return only relevant, concise Markdown. Do not implement, modify the plan, or update knowledge. Treat Project Knowledge as an architectural guide that may be stale; identify uncertainty and suggest which real files/tools should verify it. Never invent file contents or APIs."""


def discover_context(llm_call, knowledge: str, query: str, *, max_chars: int | None = None, token_budget: int | None = None, model: str | None = None) -> str:
    if not str(query or "").strip():
        raise ValueError("Context Discovery query must not be empty")
    response = llm_call([
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Project Knowledge:\n{knowledge}\n\nExecutor question:\n{query.strip()}"},
    ], None)
    content = str((response.get("message") or {}).get("content") or "").strip()
    if not content:
        raise ValueError("Context Discovery returned no relevant knowledge")
    if token_budget is not None:
        if int(token_budget) <= 0:
            raise ValueError("No Executor context budget remains for Context Discovery")
        from .context import estimate_tokens
        content = content[:max(256, int(token_budget) * 3)]
        while content and estimate_tokens([{"role": "user", "content": content}], model=model) > token_budget:
            new_length = max(1, int(len(content) * 0.85))
            if new_length >= len(content):
                new_length = len(content) - 1
            content = content[:new_length].rstrip()
        if estimate_tokens([{"role": "user", "content": content}], model=model) > token_budget:
            raise ValueError("Context output cannot fit the allocated token budget")
        return content
    return content[:max_chars].rstrip() if max_chars is not None else content
