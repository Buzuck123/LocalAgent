"""Compact, model-facing terminal diagnostic summary.

The controller owns operation polling and recovery order. This module only
formats observations; it does not authorize actions or maintain evidence IDs.
"""
from __future__ import annotations

import json
from typing import Any


def _container_state(snapshot: dict[str, Any]) -> str:
    item = snapshot.get("container_inspect")
    if not isinstance(item, dict) or item.get("returncode") != 0:
        return "unknown"
    try:
        payload = json.loads(item.get("output") or "[]")
        state = payload[0].get("State") if isinstance(payload, list) and payload else {}
        if not isinstance(state, dict):
            return "не удалось определить"
        return "running" if state.get("Running") else "stopped"
    except (TypeError, ValueError, IndexError, AttributeError):
        return "не удалось определить"


def build_diagnostic_context(
    snapshot: dict[str, Any],
    previous_evidence: list[dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Build a compact diagnostic report; previous_evidence is accepted for compatibility."""
    command = str(snapshot.get("command") or "")
    output = str(snapshot.get("terminal_output_tail") or "")
    report = {
        "command": command,
        "operation": {
            "id": str(snapshot.get("operation_id") or ""),
            "state": str(snapshot.get("operation_state") or "unknown"),
            "elapsed_seconds": round(float(snapshot.get("elapsed_seconds") or 0), 1),
            "silent_seconds": round(float(snapshot.get("idle_seconds") or 0), 1),
            "exit_code": snapshot.get("operation_exit_code"),
            "last_output": output[-2500:] or "(no output)",
            "runtime_error": str(snapshot.get("runtime_error") or snapshot.get("operation_poll_error") or "")[:500],
            "monitor_reason": str(snapshot.get("diagnostic_reason") or ""),
            "bash_continuation_pending": snapshot.get("bash_continuation_pending") is True,
        },
        "runtime": {
            "swerex_responsive": snapshot.get("runtime_responsive") is True,
            "container": _container_state(snapshot),
        },
        "important_notes": [
            "No output alone does not prove that the operation is stuck.",
            "The process list and resource usage describe the entire container, not necessarily the original operation.",
            "A SWE-ReX check confirms API availability, not useful command progress.",
            "The primary Bash session cannot be safely probed while an operation is running in it.",
            "If bash_continuation_pending=true, PS2 was received only because the command is syntactically incomplete; recovery is permitted only after lack of progress is confirmed.",
        ],
    }
    return report, []
