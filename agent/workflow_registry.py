"""Manifest-backed registry for ComfyUI API workflows."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .config import PROJECT_ROOT

WORKFLOW_ROOT = PROJECT_ROOT / "data" / "workflows"


class WorkflowError(ValueError):
    """A workflow is missing, unsafe, or incompatible with its manifest."""


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise WorkflowError(f"Cannot read workflow data: {path.name}: {exc}") from exc
    if not isinstance(value, dict):
        raise WorkflowError(f"Workflow file must contain a JSON object: {path.name}")
    return value


def load_workflow(workflow_id: str = "flux2_klein_4b") -> tuple[dict, dict]:
    """Load one registered workflow and its manifest without modifying either."""
    if not isinstance(workflow_id, str) or not workflow_id or Path(workflow_id).name != workflow_id:
        raise WorkflowError("Invalid workflow_id")
    root = WORKFLOW_ROOT / workflow_id
    if root.is_symlink() or not root.is_dir():
        raise WorkflowError(f"Unknown image workflow: {workflow_id}")
    safe_root = root.resolve()
    if WORKFLOW_ROOT.resolve() not in safe_root.parents:
        raise WorkflowError("Workflow directory escapes the registry")
    manifest_path = safe_root / "manifest.json"
    if manifest_path.is_symlink() or not manifest_path.is_file():
        raise WorkflowError("Workflow manifest is missing or unsafe")
    manifest = _read_json(manifest_path)
    workflow_name = manifest.get("workflow_file", "workflow.json")
    if not isinstance(workflow_name, str) or Path(workflow_name).name != workflow_name:
        raise WorkflowError("Invalid workflow_file in manifest")
    workflow_path = safe_root / workflow_name
    if workflow_path.is_symlink() or not workflow_path.is_file():
        raise WorkflowError("Workflow graph is missing or unsafe")
    graph = _read_json(workflow_path)
    required_nodes = manifest.get("nodes")
    if not isinstance(required_nodes, dict):
        raise WorkflowError("Workflow manifest must define node mappings")
    required_keys = ["prompt", "seed", "scheduler", "latent", "guider", "output"]
    if manifest.get("supports_reference"):
        required_keys.extend(["reference_image", "reference_encode", "reference_latent"])
    for key in required_keys:
        node_id = str(required_nodes.get(key, ""))
        if node_id not in graph or not isinstance(graph[node_id], dict) or not isinstance(graph[node_id].get("inputs"), dict):
            raise WorkflowError(f"Workflow is missing mapped node: {key}")
    if not isinstance(manifest.get("constraints"), dict):
        raise WorkflowError("Workflow manifest has no constraints")
    return graph, manifest


def validate_dimensions(width: int, height: int, manifest: dict) -> tuple[int, int]:
    """Validate dimensions strictly; never silently resize user-requested output."""
    if isinstance(width, bool) or not isinstance(width, int):
        raise ValueError("width must be a positive integer")
    if isinstance(height, bool) or not isinstance(height, int):
        raise ValueError("height must be a positive integer")
    limits = manifest["constraints"]
    minimum = int(limits.get("min_dimension", 16))
    maximum = int(limits.get("max_dimension", 4096))
    multiple = int(limits.get("multiple_of", 16))
    max_pixels = int(limits.get("max_pixels", 500000))
    if width < minimum or height < minimum or width > maximum or height > maximum:
        raise ValueError(f"Image dimensions must each be between {minimum} and {maximum} pixels")
    if width % multiple or height % multiple:
        raise ValueError(f"width and height must both be multiples of {multiple}; requested {width}x{height} was not changed")
    if width * height > max_pixels:
        raise ValueError(f"Requested image is {width * height:,} pixels; maximum is {max_pixels:,}")
    return width, height
