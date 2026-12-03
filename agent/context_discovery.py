"""On-demand knowledge lookup isolated from the Executor conversation."""
from __future__ import annotations

SYSTEM_PROMPT = """You are LocalAgent Context Discovery. Answer one Executor question using the supplied Project Knowledge and accepted handoffs. Return only relevant, concise Markdown. Do not implement, modify the plan, or update knowledge. Treat Project Knowledge as an architectural guide that may be stale; identify uncertainty and suggest which real files/tools should verify it. Never invent file contents or APIs."""


def discover_context(llm_call, knowledge: str, query: str, *, max_chars: int = 8_000) -> str:
    if not str(query or "").strip():
        raise ValueError("Context Discovery query must not be empty")
    response = llm_call([
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Project Knowledge:\n{knowledge}\n\nExecutor question:\n{query.strip()}"},
    ], None)
    content = str((response.get("message") or {}).get("content") or "").strip()
    if not content:
        raise ValueError("Context Discovery returned no relevant knowledge")
    return content[:max_chars].rstrip()
