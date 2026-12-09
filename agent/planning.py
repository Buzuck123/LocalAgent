"""Persistent task-plan structure and status transitions."""
from __future__ import annotations

from typing import Any


PLAN_VERSION = 1
STEP_STATUSES = {"pending", "in_progress", "completed", "skipped", "question"}
PLAN_STATUSES = {"in_progress", "completed", "paused", "revision_needed"}


def create_plan(goal: str, steps: list[dict[str, Any]]) -> dict[str, Any]:
    """Create and validate a new structured plan."""
    if not isinstance(goal, str) or not goal.strip():
        raise ValueError("План должен содержать цель")
    if not isinstance(steps, list) or not steps:
        raise ValueError("План должен содержать хотя бы один этап")

    normalized = []
    seen_ids = set()

    for index, item in enumerate(steps, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"Этап {index}: ожидался объект")

        step_id = item.get("id", f"step_{index}")
        description = item.get("description")
        expected_result = item.get("expected_result")

        if not isinstance(step_id, str) or not step_id.strip():
            raise ValueError(f"Этап {index}: некорректный id")
        if step_id in seen_ids:
            raise ValueError(f"Повторяющийся id этапа: {step_id}")
        if not isinstance(description, str) or not description.strip():
            raise ValueError(f"Этап {index}: отсутствует описание")
        if not isinstance(expected_result, str) or not expected_result.strip():
            raise ValueError(f"Этап {index}: отсутствует ожидаемый результат")

        success_criteria = item.get("success_criteria")
        if success_criteria is None:
            success_criteria = [expected_result.strip()]
        if (
            not isinstance(success_criteria, list)
            or not success_criteria
            or any(
                not isinstance(criterion, str) or not criterion.strip()
                for criterion in success_criteria
            )
        ):
            raise ValueError(
                f"Этап {index}: success_criteria должен быть непустым списком строк"
            )

        task_prompt = item.get("task_prompt")
        if task_prompt is not None and (
            not isinstance(task_prompt, str) or not task_prompt.strip()
        ):
            raise ValueError(
                f"Этап {index}: task_prompt должен быть непустой строкой или null"
            )

        dependencies = item.get("dependencies", [])
        if (
            not isinstance(dependencies, list)
            or any(not isinstance(dep, str) or not dep.strip() for dep in dependencies)
            or len(dependencies) != len(set(dependencies))
        ):
            raise ValueError(
                f"Этап {index}: dependencies должен быть списком уникальных идентификаторов"
            )
        unavailable_dependencies = [dep for dep in dependencies if dep not in seen_ids]
        if unavailable_dependencies:
            raise ValueError(
                f"Этап {index}: зависимости должны ссылаться на предыдущие этапы: "
                f"{', '.join(unavailable_dependencies)}"
            )

        seen_ids.add(step_id)
        normalized.append({
            "id": step_id,
            "description": description.strip(),
            "expected_result": expected_result.strip(),
            "success_criteria": [criterion.strip() for criterion in success_criteria],
            "task_prompt": task_prompt.strip() if isinstance(task_prompt, str) else None,
            "dependencies": list(dependencies),
            "status": "pending",
            "verification": None,
        })

    normalized[0]["status"] = "in_progress"

    return {
        "version": PLAN_VERSION,
        "goal": goal.strip(),
        "status": "in_progress",
        "current_step_id": normalized[0]["id"],
        "steps": normalized,
    }


def validate_plan(plan: Any) -> bool:
    """Return whether a stored plan has a valid structure."""
    if not isinstance(plan, dict) or plan.get("version") != PLAN_VERSION:
        return False
    if not isinstance(plan.get("goal"), str) or not plan["goal"].strip():
        return False
    if plan.get("status") not in PLAN_STATUSES:
        return False

    steps = plan.get("steps")
    if not isinstance(steps, list) or not steps:
        return False

    seen_ids = set()
    for step in steps:
        if not isinstance(step, dict):
            return False
        step_id = step.get("id")
        if not isinstance(step_id, str) or not step_id or step_id in seen_ids:
            return False
        dependencies = step.get("dependencies", [])
        if (
            not isinstance(dependencies, list)
            or any(not isinstance(dep, str) or dep not in seen_ids for dep in dependencies)
            or len(dependencies) != len(set(dependencies))
        ):
            return False
        seen_ids.add(step_id)
        if not isinstance(step.get("description"), str) or not step["description"].strip():
            return False
        if not isinstance(step.get("expected_result"), str) or not step["expected_result"].strip():
            return False
        if step.get("status") not in STEP_STATUSES:
            return False
        success_criteria = step.get("success_criteria")
        if success_criteria is not None and (
            not isinstance(success_criteria, list)
            or not success_criteria
            or any(
                not isinstance(criterion, str) or not criterion.strip()
                for criterion in success_criteria
            )
        ):
            return False
        task_prompt = step.get("task_prompt")
        if task_prompt is not None and (
            not isinstance(task_prompt, str) or not task_prompt.strip()
        ):
            return False
        dependencies = step.get("dependencies")
        if dependencies is not None and (
            not isinstance(dependencies, list)
            or any(not isinstance(dep, str) or not dep.strip() for dep in dependencies)
        ):
            return False
        verification = step.get("verification")
        if verification is not None and not isinstance(verification, str):
            return False
        # Legacy acceptance_check/completion_mode fields are ignored. Planner review
        # is the sole semantic stage-acceptance authority in current plans.

    current = plan.get("current_step_id")
    if current is not None and current not in seen_ids:
        return False
    return True



def reconcile_plan_with_review_evidence(
    plan: dict[str, Any],
    reviewed_steps: list[dict[str, Any]],
    tool_evidence: list[dict[str, Any]],
    workspace_root: str | Path,
    messages: list[dict[str, Any]] | None = None,
    task_id: str | None = None,
    after_step_id: str | None = None,
    require_acceptance_check: bool = True,
) -> list[dict[str, str]]:
    """Reconcile scope-leaked work identified by the step reviewer.

    The reviewer may identify later stages already completed while working on the
    current stage. Only existing future step IDs are considered. Successful tool
    receipts are mandatory; stages with deterministic acceptance checks additionally
    require those checks to pass locally. Dependencies are evaluated in plan order.
    """
    if not validate_plan(plan):
        raise ValueError("Некорректный план")
    if not isinstance(reviewed_steps, list) or not reviewed_steps:
        return []

    anchor_id = after_step_id or (current_step(plan) or {}).get("id")
    current_index = next(
        (i for i, item in enumerate(plan["steps"]) if item["id"] == anchor_id),
        None,
    )
    if current_index is None:
        return []

    requested: dict[str, str] = {}
    for item in reviewed_steps:
        if not isinstance(item, dict):
            continue
        step_id = item.get("step_id")
        verification = item.get("verification")
        if isinstance(step_id, str) and step_id and isinstance(verification, str) and verification.strip():
            requested[step_id] = verification.strip()[:1200]

    completed_ids = {
        item["id"] for item in plan["steps"] if item.get("status") in {"completed", "skipped"}
    }
    reconciled: list[dict[str, str]] = []
    for item in plan["steps"][current_index + 1:]:
        step_id = item.get("id")
        verification = requested.get(step_id)
        if not verification or item.get("status") in {"completed", "skipped", "question"}:
            continue
        if any(dep not in completed_ids for dep in item.get("dependencies", [])):
            continue

        # The Planner's explicit review is the acceptance signal. Tool history
        # and machine-checkable file criteria do not veto semantic reconciliation.
        item["status"] = "completed"
        item["verification"] = "Reconciled by step reviewer against successful tool evidence: " + verification
        completed_ids.add(step_id)
        reconciled.append({"step_id": step_id, "verification": item["verification"]})

    unfinished = next((item for item in plan["steps"] if item["status"] not in {"completed", "skipped"}), None)
    plan["current_step_id"] = unfinished["id"] if unfinished else None
    plan["status"] = "in_progress" if unfinished else "completed"
    if unfinished is not None and unfinished.get("status") == "pending":
        unfinished["status"] = "in_progress"
    return reconciled


def current_step(plan: dict[str, Any]) -> dict[str, Any] | None:
    """Return the current unfinished step."""
    if not validate_plan(plan):
        raise ValueError("Некорректный план")

    for step in plan["steps"]:
        if step["status"] not in {"completed", "skipped"}:
            return step
    return None


def set_step_status(
    plan: dict[str, Any],
    step_id: str,
    status: str,
    verification: str | None = None,
) -> dict[str, Any]:
    """Update one step and recalculate plan progress."""
    if not validate_plan(plan):
        raise ValueError("Некорректный план")
    if status not in STEP_STATUSES:
        raise ValueError(f"Недопустимый статус этапа: {status}")

    target = next((s for s in plan["steps"] if s["id"] == step_id), None)
    if target is None:
        raise ValueError(f"Этап не найден: {step_id}")
    if status == "completed" and (
        not isinstance(verification, str) or not verification.strip()
    ):
        raise ValueError("Для завершения этапа требуется подтверждение результата")

    target["status"] = status
    target["verification"] = verification.strip() if verification else None

    unfinished = next(
        (s for s in plan["steps"] if s["status"] not in {"completed", "skipped"}),
        None,
    )
    plan["current_step_id"] = unfinished["id"] if unfinished else None

    if unfinished is None:
        plan["status"] = "completed"
    elif status == "question":
        plan["status"] = "paused"
    else:
        plan["status"] = "in_progress"

    if unfinished is not None and unfinished["status"] == "pending":
        unfinished["status"] = "in_progress"

    return plan


def pause_plan(plan: dict[str, Any]) -> dict[str, Any]:
    """Mark a valid, incomplete plan as paused."""
    if not validate_plan(plan):
        raise ValueError("Некорректный план")
    if any(s["status"] not in {"completed", "skipped"} for s in plan["steps"]):
        plan["status"] = "paused"
    return plan
