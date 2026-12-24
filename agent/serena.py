"""Lazy stdio MCP integration for Serena.

The LocalAgent backend owns the Serena subprocess. Tool metadata is discovered
from the live MCP server; this module only applies role-based advertisement.
"""
from __future__ import annotations

import atexit
import json
import logging
import os
import re
import select
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

PROTOCOL_VERSION = "2024-11-05"
DEFAULT_TIMEOUT = 240.0

# Keep Serena's public tool names and schemas intact. Optional tools are
# advertised only when the running Serena configuration actually exposes them.
READ_TOOLS = {
    "find_symbol",
    "get_symbols_overview",
    "find_referencing_symbols",
    "find_implementations",
    "find_declaration",
    "get_diagnostics_for_file",
    "get_diagnostics_for_symbol",
    "search_for_pattern",
    "find_file",
}
EDIT_TOOLS = {
    "rename_symbol",
    "replace_symbol_body",
    "insert_before_symbol",
    "insert_after_symbol",
    "safe_delete_symbol",
}
ROLE_TOOLS = {
    "planner": READ_TOOLS | EDIT_TOOLS,
    "executor": READ_TOOLS | EDIT_TOOLS,
    "context_builder": READ_TOOLS,
}


class SerenaError(RuntimeError):
    """Serena could not be started or an MCP operation failed."""


def _map_value(value: Any, mapper):
    if isinstance(value, dict):
        return {key: _map_value(item, mapper) for key, item in value.items()}
    if isinstance(value, list):
        return [_map_value(item, mapper) for item in value]
    if isinstance(value, str):
        return mapper(value)
    return value


class SerenaClient:
    """One synchronous JSON-RPC MCP client backed by a Serena stdio process."""

    def __init__(self, project_root: str | Path, *, command: str | None = None,
                 timeout: float = DEFAULT_TIMEOUT, popen=subprocess.Popen):
        self.project_root = Path(project_root).expanduser().resolve()
        self.command = command or os.getenv(
            "SERENA_COMMAND",
            str(Path.home() / ".local/share/uv/tools/serena-agent/bin/serena"),
        )
        self.timeout = float(timeout)
        self._popen = popen
        self._process = None
        self._lock = threading.RLock()
        self._next_id = 0
        self._read_buffer = b""
        self._optional_restart_done = False
        self._startup_error: str | None = None
        self._tools: dict[str, dict] = {}
        self.initial_instructions = ""

    @property
    def running(self) -> bool:
        return self._process is not None and self._process.poll() is None

    def start(self) -> None:
        with self._lock:
            if self.running:
                return
            if self._startup_error:
                raise SerenaError(self._startup_error)
            executable = shutil.which(self.command) if os.path.sep not in self.command else self.command
            if not executable or not Path(executable).is_file():
                self._startup_error = f"Serena executable not found: {self.command}"
                raise SerenaError(self._startup_error)
            if not self.project_root.is_dir():
                self._startup_error = f"Serena project directory does not exist: {self.project_root}"
                raise SerenaError(self._startup_error)
            args = [
                executable, "start-mcp-server",
                "--project", str(self.project_root),
                "--context", "desktop-app",
                "--transport", "stdio",
                "--agent-interface", "tools",
                "--open-web-dashboard", "false",
                "--log-level", "WARNING",
            ]
            try:
                self._read_buffer = b""
                self._process = self._popen(
                    args, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL, bufsize=0, cwd=str(self.project_root),
                )
                self._rpc("initialize", {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {},
                    "clientInfo": {"name": "LocalAgent", "version": "1.0"},
                })
                self._notify("notifications/initialized", {})
                listed = self._rpc("tools/list", {})
                self._tools = {
                    item["name"]: item for item in (listed.get("tools") or [])
                    if isinstance(item, dict) and isinstance(item.get("name"), str)
                }
                if not self._tools:
                    raise SerenaError("Serena MCP server returned no tools")
                if (
                    "get_diagnostics_for_symbol" not in self._tools
                    and not self._optional_restart_done
                    and self._enable_optional_diagnostic_tool()
                ):
                    # Serena auto-generates project.yml during startup. Enable
                    # this one useful optional LSP diagnostic, then reload config.
                    self._optional_restart_done = True
                    self.close()
                    self.start()
                    return
                if "initial_instructions" in self._tools:
                    result = self._rpc("tools/call", {
                        "name": "initial_instructions", "arguments": {},
                    })
                    self.initial_instructions = self._result_text(self._map_result_paths(result))
                self._startup_error = None
            except Exception as exc:
                self.close()
                self._startup_error = f"{type(exc).__name__}: {str(exc)[:1800]}"
                raise

    def _enable_optional_diagnostic_tool(self) -> bool:
        config_path = self.project_root / ".serena" / "project.yml"
        if not config_path.is_file() or config_path.is_symlink():
            return False
        try:
            content = config_path.read_text(encoding="utf-8")
            fixed_inline = re.search(r"(?m)^fixed_tools:\s*\[([^]]*)\]", content)
            fixed_block = re.search(r"(?m)^fixed_tools:\s*\n(?:[ \t]+-\s*\S[^\n]*\n?)+", content)
            if (fixed_inline and fixed_inline.group(1).strip()) or fixed_block:
                return False

            inline = re.search(r"(?m)^included_optional_tools:\s*\[([^]]*)\]\s*$", content)
            if inline:
                names = [item.strip().strip("\\\"'") for item in inline.group(1).split(",") if item.strip()]
                if "get_diagnostics_for_symbol" in names:
                    return False
                names.append("get_diagnostics_for_symbol")
                replacement = "included_optional_tools: [" + ", ".join(names) + "]"
                updated = content[:inline.start()] + replacement + content[inline.end():]
            else:
                key = re.search(r"(?m)^included_optional_tools:\s*$", content)
                if key:
                    block_end = re.search(r"(?m)^(?=\S)", content[key.end():])
                    insert_at = key.end() + (block_end.start() if block_end else len(content[key.end():]))
                    block = content[key.end():insert_at]
                    if "get_diagnostics_for_symbol" in block:
                        return False
                    updated = content[:insert_at].rstrip("\n") + (
                        "\n  - get_diagnostics_for_symbol\n"
                    ) + content[insert_at:]
                else:
                    updated = content.rstrip() + (
                        "\n\nincluded_optional_tools:\n  - get_diagnostics_for_symbol\n"
                    )
            if updated == content:
                return False
            config_path.write_text(updated, encoding="utf-8")
            return True
        except OSError:
            logger.warning("Could not enable Serena's optional symbol diagnostics in %s", config_path, exc_info=True)
            return False

    def _read_message(self) -> dict:
        process = self._process
        if process is None or process.stdout is None:
            raise SerenaError("Serena process is not running")
        deadline = time.monotonic() + self.timeout
        while b"\n" not in self._read_buffer:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise SerenaError(f"Timed out waiting for Serena (>{self.timeout:g}s)")
            ready, _, _ = select.select([process.stdout], [], [], remaining)
            if not ready:
                raise SerenaError(f"Timed out waiting for Serena (>{self.timeout:g}s)")
            chunk = os.read(process.stdout.fileno(), 65536)
            if not chunk:
                code = process.poll()
                raise SerenaError(f"Serena process closed its output (exit code: {code})")
            self._read_buffer += chunk
        line, self._read_buffer = self._read_buffer.split(b"\n", 1)
        try:
            payload = json.loads(line.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise SerenaError("Serena returned invalid MCP JSON-RPC data") from exc
        if not isinstance(payload, dict):
            raise SerenaError("Serena returned a non-object MCP response")
        return payload

    def _rpc(self, method: str, params: dict) -> dict:
        if not self.running:
            raise SerenaError("Serena process is not running")
        self._next_id += 1
        request_id = self._next_id
        request = {"jsonrpc": "2.0", "id": request_id, "method": method, "params": params}
        process = self._process
        try:
            process.stdin.write(json.dumps(request, ensure_ascii=False).encode("utf-8") + b"\n")
            process.stdin.flush()
        except (BrokenPipeError, OSError) as exc:
            raise SerenaError("Could not write to Serena MCP process") from exc
        deadline = time.monotonic() + self.timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise SerenaError(f"Timed out waiting for Serena method {method}")
            old_timeout = self.timeout
            self.timeout = remaining
            try:
                message = self._read_message()
            finally:
                self.timeout = old_timeout
            if message.get("id") != request_id:
                # Notifications and unrelated messages do not satisfy this call.
                continue
            if message.get("error"):
                error = message["error"]
                raise SerenaError(str(error.get("message") or error)[:2000])
            result = message.get("result")
            return result if isinstance(result, dict) else {}

    def _notify(self, method: str, params: dict) -> None:
        if not self.running:
            raise SerenaError("Serena process is not running")
        self._process.stdin.write(json.dumps({
            "jsonrpc": "2.0", "method": method, "params": params,
        }, ensure_ascii=False).encode("utf-8") + b"\n")
        self._process.stdin.flush()

    @staticmethod
    def _result_text(result: dict) -> str:
        content = result.get("content")
        if isinstance(content, list):
            return "\n".join(
                str(item.get("text") or "") for item in content
                if isinstance(item, dict) and item.get("type") == "text"
            ).strip()
        return str(result.get("structuredContent") or "")

    def list_tools(self, role: str | None = None) -> list[dict]:
        with self._lock:
            self.start()
            allowed = ROLE_TOOLS.get(role) if role else None
            result = []
            for name, tool in self._tools.items():
                if allowed is not None and name not in allowed:
                    continue
                # MCP inputSchema is the canonical schema. Preserve descriptions,
                # names and the complete schema; do not synthesize parameters.
                result.append({
                    "type": "function",
                    "function": {
                        "name": name,
                        "description": str(tool.get("description") or ""),
                        "parameters": tool.get("inputSchema") or {"type": "object", "properties": {}},
                    },
                })
            return result

    def supports(self, name: str) -> bool:
        with self._lock:
            return name in self._tools

    def call_tool(self, name: str, arguments: dict) -> dict:
        with self._lock:
            self.start()
            if name not in self._tools:
                raise SerenaError(f"Serena does not expose tool: {name}")
            mapped = _map_value(arguments, self._to_serena_path)
            result = self._rpc("tools/call", {"name": name, "arguments": mapped})
            result = self._map_result_paths(result)
            if result.get("isError"):
                raise SerenaError(self._result_text(result) or f"Serena tool failed: {name}")
            return result

    @staticmethod
    def _to_serena_path(value: str) -> str:
        if value == "/host-workspace" or value.startswith("/host-workspace/"):
            from .tools import _virtual_path
            path, _namespace = _virtual_path(value, label="Serena path", allow_work_root=True)
            return str(path)
        return value

    def _map_result_paths(self, value: Any, key: str | None = None):
        if isinstance(value, dict):
            return {name: self._map_result_paths(item, name) for name, item in value.items()}
        if isinstance(value, list):
            return [self._map_result_paths(item, key) for item in value]
        if not isinstance(value, str):
            return value
        if key == "text":
            try:
                parsed = json.loads(value)
                if isinstance(parsed, (dict, list)):
                    return json.dumps(self._map_result_paths(parsed), ensure_ascii=False, default=str)
            except json.JSONDecodeError:
                pass
        mapped = self._to_model_path(value)
        if mapped != value or key not in {"relative_path", "file_path", "path"}:
            return mapped
        # Serena normally returns project-relative paths. Convert those to the
        # same workspace-visible absolute paths used by the rest of LocalAgent.
        try:
            from .config import settings
            workspace_root = (settings.workspace_path / "work").resolve()
            project_root = self.project_root.resolve()
            if project_root != workspace_root and workspace_root not in project_root.parents:
                return value
            relative = Path(value)
            if relative.is_absolute() or any(part in {"..", "."} for part in relative.parts):
                if value not in {"", "."}:
                    return value
            project_prefix = project_root.relative_to(workspace_root).as_posix()
            suffix = relative.as_posix() if value not in {"", "."} else ""
            parts = [part for part in (project_prefix, suffix) if part and part != "."]
            return "/host-workspace/" + "/".join(parts)
        except (OSError, ValueError):
            return value

    @staticmethod
    def _to_model_path(value: str) -> str:
        try:
            from .config import settings
            root = (settings.workspace_path / "work").resolve()
            path = Path(value)
            if path.is_absolute():
                resolved = path.resolve()
                if resolved == root:
                    return "/host-workspace"
                if root in resolved.parents:
                    return "/host-workspace/" + resolved.relative_to(root).as_posix()
            # Some Serena tools include absolute paths inside explanatory text.
            # Translate those too, so host paths never leak into model-visible output.
            host_prefix = str(root)
            if host_prefix in value:
                return value.replace(host_prefix, "/host-workspace")
        except (OSError, ValueError):
            pass
        return value

    def close(self) -> None:
        with self._lock:
            process, self._process = self._process, None
            self._tools = {}
            self.initial_instructions = ""
            if process is None:
                return
            try:
                if process.stdin:
                    process.stdin.close()
            except OSError:
                pass
            try:
                process.wait(timeout=3)
                return
            except subprocess.TimeoutExpired:
                pass
            try:
                process.terminate()
                process.wait(timeout=3)
            except Exception:
                try:
                    process.kill()
                    process.wait(timeout=2)
                except Exception:
                    pass


class SerenaManager:
    """Owns at most one lazy Serena process per active LocalAgent task."""

    def __init__(self, client_factory=SerenaClient):
        self._client_factory = client_factory
        self._clients: dict[str, SerenaClient] = {}
        self._lock = threading.RLock()

    def get(self, task_id: str, project_root: str | Path) -> SerenaClient:
        key = str(task_id)
        root = str(Path(project_root).expanduser().resolve())
        with self._lock:
            client = self._clients.get(key)
            if client and str(client.project_root) != root:
                client.close()
                self._clients.pop(key, None)
                client = None
            if client is None:
                client = self._client_factory(root)
                self._clients[key] = client
            return client

    def close_task(self, task_id: str) -> None:
        with self._lock:
            client = self._clients.pop(str(task_id), None)
        if client:
            client.close()

    def close_all(self) -> None:
        with self._lock:
            clients = list(self._clients.values())
            self._clients.clear()
        for client in clients:
            client.close()


serena_manager = SerenaManager()
atexit.register(serena_manager.close_all)
