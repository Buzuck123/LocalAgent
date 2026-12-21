"""Project-scoped Markdown knowledge owned by the Planner.

Knowledge is stored inside the project root so accepted Git checkpoints keep
source code, handoffs, and current knowledge at the same revision.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Callable

KNOWLEDGE_DIR = Path(".localagent") / "knowledge"
CURRENT_DOCS = {
    "project_brief.md": "# Project Brief\n\nPlanner-owned notes only. Do not store the original request, overall goal, or full plan in this shared file.\n",
    "architecture.md": "# Architecture Map\n\nCurrent components, responsibilities, and relationships.\n",
    "contracts.md": "# Implementation Contracts\n\nCurrent APIs, schemas, interfaces, and integration conventions.\n",
    "decisions.md": "# Important Decisions\n\nSignificant technical decisions, rationale, and superseded choices.\n",
}
MANIFEST = "manifest.md"


def knowledge_root(project_root: str | Path) -> Path:
    return Path(project_root).resolve() / KNOWLEDGE_DIR


def initialize(project_root: str | Path, initial_docs: dict[str, str] | None = None) -> Path:
    root = knowledge_root(project_root)
    root.mkdir(parents=True, exist_ok=True)
    docs = dict(CURRENT_DOCS)
    if initial_docs:
        for name, content in initial_docs.items():
            if name in CURRENT_DOCS and isinstance(content, str) and content.strip():
                docs[name] = content.strip() + "\n"
    for name, content in docs.items():
        path = root / name
        if not path.exists():
            path.write_text(content, encoding="utf-8")
    (root / "handoffs").mkdir(exist_ok=True)
    update_manifest(project_root)
    return root


def read_current(project_root: str | Path) -> dict[str, str]:
    root = knowledge_root(project_root)
    return {
        name: (root / name).read_text(encoding="utf-8")
        for name in (*CURRENT_DOCS.keys(), MANIFEST)
        if (root / name).is_file()
    }


def validate_document(name: str, content: str) -> None:
    if name not in CURRENT_DOCS:
        raise ValueError(f"Unknown Project Knowledge document: {name}")
    if not isinstance(content, str) or not content.strip():
        raise ValueError(f"Project Knowledge document is empty: {name}")
    if len(content) > 250_000:
        raise ValueError(f"Project Knowledge document is unexpectedly large: {name}")
    if not content.lstrip().startswith("#"):
        raise ValueError(f"Project Knowledge document must be Markdown with a heading: {name}")


def apply_document_updates(project_root: str | Path, updates: dict[str, str]) -> list[str]:
    """Validate all updates first, then replace only explicitly affected documents."""
    root = knowledge_root(project_root)
    staged: dict[str, str] = {}
    for name, content in updates.items():
        validate_document(name, content)
        staged[name] = content.rstrip() + "\n"
    root.mkdir(parents=True, exist_ok=True)
    for name, content in staged.items():
        target = root / name
        temporary = target.with_suffix(target.suffix + ".tmp")
        temporary.write_text(content, encoding="utf-8")
        temporary.replace(target)
    update_manifest(project_root)
    return list(staged)


def save_handoff(project_root: str | Path, task_id: str, stage_id: str, markdown: str) -> Path:
    if not isinstance(markdown, str) or not markdown.strip():
        raise ValueError("Executor handoff must be non-empty Markdown")
    safe_task = re.sub(r"[^a-zA-Z0-9_-]", "_", str(task_id))
    safe_stage = re.sub(r"[^a-zA-Z0-9_-]", "_", str(stage_id))
    root = knowledge_root(project_root) / "handoffs"
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"task_{safe_task}_stage_{safe_stage}.md"
    content = markdown.strip() + "\n"
    temporary = path.with_suffix(".md.tmp")
    temporary.write_text(content, encoding="utf-8")
    temporary.replace(path)
    update_manifest(project_root)
    return path


def update_manifest(project_root: str | Path) -> Path:
    root = knowledge_root(project_root)
    lines = ["# Project Knowledge Manifest", "", "Current Planner-maintained documents and accepted stage handoffs.", ""]
    for name in CURRENT_DOCS:
        path = root / name
        status = "present" if path.is_file() else "missing"
        lines.append(f"- [{name}]({name}) — {status}")
    handoffs = sorted((root / "handoffs").glob("*.md")) if (root / "handoffs").exists() else []
    lines.extend(["", "## Accepted Handoffs", ""])
    if handoffs:
        lines.extend(f"- [ {path.name} ](handoffs/{path.name})" for path in handoffs)
    else:
        lines.append("- No accepted stage handoffs yet.")
    target = root / MANIFEST
    temporary = target.with_suffix(".md.tmp")
    temporary.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    temporary.replace(target)
    return target


def collect_context_sources(project_root: str | Path, *, include_handoffs: bool = True) -> str:
    docs = read_current(project_root)
    parts = []
    for name in CURRENT_DOCS:
        if docs.get(name, "").strip():
            parts.append(f"## Source: {name}\n\n{docs[name].strip()}")
    if include_handoffs:
        root = knowledge_root(project_root) / "handoffs"
        if root.exists():
            for path in sorted(root.glob("*.md")):
                parts.append(f"## Source: handoffs/{path.name}\n\n{path.read_text(encoding='utf-8').strip()}")
    return "\n\n---\n\n".join(parts)


def collect_executor_context_sources(
    project_root: str | Path, *, task_id: str | None = None,
    accepted_stage_ids: list[str] | None = None,
) -> str:
    """Return Planner-visible project knowledge or a task-scoped Executor subset."""
    docs = read_current(project_root)
    parts = []
    # project_brief.md contains the original user request and complete plan.
    # It remains Planner-owned and must never enter an Executor Context Package.
    for name in ("architecture.md", "contracts.md", "decisions.md"):
        content = docs.get(name, "")
        if content.strip():
            parts.append(f"## Source: {name}\n\n{content.strip()}")

    root = knowledge_root(project_root) / "handoffs"
    if task_id is None:
        # Planner-side project discovery may inspect the whole Project Knowledge.
        handoff_paths = sorted(root.glob("*.md")) if root.exists() else []
    else:
        # Executor handoffs are scoped by task and accepted stage. Never expose
        # another task's work or stale handoffs for reopened stages.
        safe_task = re.sub(r"[^a-zA-Z0-9_-]", "_", str(task_id))
        handoff_paths = []
        for stage_id in (accepted_stage_ids if isinstance(accepted_stage_ids, list) else []):
            safe_stage = re.sub(r"[^a-zA-Z0-9_-]", "_", str(stage_id))
            handoff_paths.append(root / f"task_{safe_task}_stage_{safe_stage}.md")
    for path in handoff_paths:
        if path.is_file():
            content = path.read_text(encoding="utf-8").strip()
            if content:
                parts.append(f"## Source: handoffs/{path.name}\n\n{content}")
    return "\n\n---\n\n".join(parts)
