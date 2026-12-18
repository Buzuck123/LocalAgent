"""Execution abstraction and SWE-ReX 1.4.0 implementation.

This module deliberately knows nothing about Podman or conversation storage.
"""
from __future__ import annotations

import logging
import uuid
from typing import Any, Protocol

logger = logging.getLogger(__name__)


# SWE-ReX only yields control for prompts listed in BashAction.expect.
# Cover common package-manager/scaffolding prompts without treating arbitrary
# output lines as requests for input.
DEFAULT_INTERACTIVE_PROMPT_PATTERNS = (
    r"(?i)ok to proceed\?\s*\([^)]+\)\s*$",
    r"(?im)(?:^|\r?\n)\s*\[[yYnN]/[yYnN]\]\s*$",
    r"(?im)(?:^|\r?\n)\s*\([yYnN]/[yYnN]\)\s*$",
    r"(?im)(?:^|\r?\n)\s*(?:package name|project name|name|directory|destination|target path|path|input|value|url|token|version|title|description|username|user name|password|passphrase|email|access token|branch name)\s*:\s*$",
    r"(?im)(?:^|\r?\n)\s*[^\r\n]{1,100}\?\s*$",
    r"(?im)(?:^|\r?\n)\s*enter\b[^\r\n]{0,100}:\s*$",
    r"(?im)(?:^|\r?\n)\s*(?:[?›>]\s*)?select\s+(?:a|an|the)?\s*[^\r\n]{1,100}:\s*$",
    r"(?i)press any key to continue\.?\s*$",
    r"(?i)(?:continue|proceed|confirm|overwrite|replace|install)\?\s*(?:\[[yYnN/]+\]|\([^)]+\))?\s*$",
)


class SandboxRuntime(Protocol):
    def is_alive(self) -> bool: ...
    def ensure_session(self, session: str = "main") -> bool: ...
    def run(self, command: str, *, session: str = "main", timeout: int = 120) -> dict[str, Any]: ...
    def start_operation(self, command: str, *, session: str = "main", timeout: int | None = None,
                        idempotency_key: str | None = None) -> dict[str, Any]: ...
    def get_operation(self, operation_id: str, *, session: str = "main", cursor: int = 0,
                      max_output_chars: int = 65536, wait_timeout: float = 0.0) -> dict[str, Any]: ...
    def interrupt_operation(self, operation_id: str, *, session: str = "main") -> dict[str, Any]: ...
    def send_input(self, operation_id: str, value: str, *, session: str = "main", sendline: bool = True) -> dict[str, Any]: ...
    def resize_terminal(self, *, session: str = "main", rows: int = 24, cols: int = 80) -> None: ...
    def close_session(self, session: str = "main") -> None: ...
    def upload_file(self, source_path: str, target_path: str) -> None: ...


class SwerexRemoteRuntime:
    """Synchronous adapter over SWE-ReX's asynchronous RemoteRuntime API."""

    def __init__(self, *, host: str, port: int, auth_token: str, loop_runner, timeout: float = 10.0):
        from swerex.runtime.remote import RemoteRuntime
        self._runner = loop_runner
        self._runtime = RemoteRuntime(
            auth_token=auth_token, host=host, port=port, timeout=timeout,
        )

    def _call(self, awaitable, timeout: float = 180):
        return self._runner(awaitable, timeout=timeout)

    @staticmethod
    def _name(exc: BaseException) -> str:
        return type(exc).__name__

    @staticmethod
    def _has_exception_named(exc: BaseException, *names: str) -> bool:
        """Find an exception type through AnyIO groups and chained exceptions."""
        pending = [exc]
        seen: set[int] = set()
        wanted = set(names)
        while pending:
            current = pending.pop()
            if id(current) in seen:
                continue
            seen.add(id(current))
            if type(current).__name__ in wanted:
                return True
            nested = getattr(current, "exceptions", None)
            if nested:
                pending.extend(item for item in nested if isinstance(item, BaseException))
            cause = getattr(current, "__cause__", None)
            context = getattr(current, "__context__", None)
            if isinstance(cause, BaseException):
                pending.append(cause)
            if isinstance(context, BaseException):
                pending.append(context)
        return False

    @staticmethod
    def _exception_chain_summary(exc: BaseException, *, limit: int = 12) -> str:
        """Return bounded diagnostics for wrapped/chained client exceptions."""
        pending = [exc]
        seen: set[int] = set()
        parts: list[str] = []
        while pending and len(parts) < limit:
            current = pending.pop(0)
            if id(current) in seen:
                continue
            seen.add(id(current))
            parts.append(f"{type(current).__module__}.{type(current).__name__}: {str(current)[:500]!r}")
            nested = getattr(current, "exceptions", None)
            if nested:
                pending.extend(item for item in nested if isinstance(item, BaseException))
            cause = getattr(current, "__cause__", None)
            context = getattr(current, "__context__", None)
            if isinstance(cause, BaseException):
                pending.append(cause)
            if isinstance(context, BaseException):
                pending.append(context)
        if pending:
            parts.append("…")
        return " <- ".join(parts)

    @staticmethod
    def _is_timeout_exception(exc: BaseException) -> bool:
        name = type(exc).__name__.lower()
        return isinstance(exc, TimeoutError) or "timeout" in name or "timed out" in str(exc).lower()

    def is_alive(self) -> bool:
        try:
            response = self._call(self._runtime.is_alive(timeout=2.0), timeout=5)
            return bool(getattr(response, "is_alive", response))
        except Exception:
            return False

    def ensure_session(self, session: str = "main") -> bool:
        """Ensure a Bash session exists; return True only when a new session was created."""
        from swerex.runtime.local import CreateBashSessionRequest
        try:
            self._call(self._runtime.create_session(CreateBashSessionRequest(session=session)), timeout=30)
            return True
        except Exception as exc:
            if self._has_exception_named(exc, "SessionExistsError"):
                return False
            logger.exception(
                "SWE-ReX create_session failed; client exception chain: %s",
                self._exception_chain_summary(exc),
            )
            raise

    @staticmethod
    def _result_payload(result: Any) -> dict[str, Any]:
        if isinstance(result, dict):
            data = result
        elif hasattr(result, "model_dump"):
            data = result.model_dump()
        elif hasattr(result, "dict"):
            data = result.dict()
        else:
            data = {
                key: getattr(result, key)
                for key in ("output", "stdout", "stderr", "exit_code", "return_code", "timed_out")
                if hasattr(result, key)
            }
        stdout = data.get("stdout")
        if stdout is None:
            stdout = data.get("output", "")
        stderr = data.get("stderr", "")
        failure_reason = data.get("failure_reason", "")
        if failure_reason and not stderr:
            stderr = failure_reason
        exit_code = data.get("exit_code", data.get("return_code"))
        timed_out = bool(data.get("timed_out", False)) or exit_code is None
        if exit_code is None:
            exit_code = 124 if timed_out else 1
        return {
            "stdout": str(stdout or ""),
            "stderr": str(stderr or ""),
            "exit_code": exit_code if isinstance(exit_code, int) else 1,
            "timed_out": timed_out,
        }

    def _recover_session(self, session: str) -> bool:
        """Replace a potentially desynchronized shell without touching its container."""
        from swerex.runtime.local import BashAction, CreateBashSessionRequest

        try:
            self.close_session(session)
            self._call(
                self._runtime.create_session(CreateBashSessionRequest(session=session)),
                timeout=30,
            )
            probe = self._call(
                self._runtime.run_in_session(
                    BashAction(command="printf '__LOCALAGENT_SHELL_READY__\\n'", session=session,
                               timeout=5, check="silent")
                ),
                timeout=15,
            )
            payload = self._result_payload(probe)
            return payload["exit_code"] == 0 and "__LOCALAGENT_SHELL_READY__" in payload["stdout"]
        except Exception as exc:
            logger.warning("SWE-ReX shell recovery failed (%s)", type(exc).__name__)
            return False

    def run(self, command: str, *, session: str = "main", timeout: int = 120) -> dict[str, Any]:
        from swerex.runtime.local import BashAction

        def invoke():
            try:
                action = BashAction(command=command, session=session, timeout=timeout, check="silent")
            except TypeError:
                action = BashAction(command=command, session=session)
            return self._call(self._runtime.run_in_session(action), timeout=timeout + 60)

        session_recreated = False
        try:
            result = invoke()
        except Exception as exc:
            if self._has_exception_named(exc, "SessionDoesNotExistError"):
                session_recreated = bool(self.ensure_session(session))
                result = invoke()
            elif self._is_timeout_exception(exc):
                recovered = self._recover_session(session)
                return {
                    "stdout": "",
                    "stderr": f"Command timed out after {timeout} seconds. " +
                              ("The Bash session was reset; filesystem changes already made may remain." if recovered
                               else "The Bash session could not be recovered; further terminal calls are unsafe."),
                    "exit_code": 124,
                    "timed_out": True,
                    "shell_recovered": recovered,
                    "shell_state_reset": recovered,
                }
            else:
                raise

        payload = self._result_payload(result)
        if session_recreated:
            # Expose that the health-check command itself had to create a new
            # PTY, so the terminal facade can report loss of shell-local state.
            payload["shell_recovered"] = True
        if payload["timed_out"]:
            recovered = self._recover_session(session)
            payload["shell_recovered"] = recovered
            payload["shell_state_reset"] = recovered
            note = ("Bash session reset successfully; filesystem changes already made may remain."
                    if recovered else
                    "Bash session recovery failed; further terminal calls are unsafe.")
            payload["stderr"] = (payload.get("stderr", "") + "\n" + note).strip()
        return payload

    @staticmethod
    def _dump_model(value: Any) -> dict[str, Any]:
        if isinstance(value, dict):
            return value
        if hasattr(value, "model_dump"):
            return value.model_dump()
        if hasattr(value, "dict"):
            return value.dict()
        return dict(vars(value))

    def start_operation(self, command: str, *, session: str = "main", timeout: int | None = None,
                        idempotency_key: str | None = None) -> dict[str, Any]:
        """Start a SWE-ReX background operation without waiting for process exit."""
        from swerex.runtime.abstract import BashAction, StartOperationRequest
        action = BashAction(
            command=command, session=session, timeout=timeout, check="silent",
            is_interactive_command=True,
            expect=list(DEFAULT_INTERACTIVE_PROMPT_PATTERNS),
        )
        request = StartOperationRequest(action=action, idempotency_key=idempotency_key or uuid.uuid4().hex)
        result = self._call(self._runtime.start_operation(request), timeout=30)
        return self._dump_model(result)

    def get_operation(self, operation_id: str, *, session: str = "main", cursor: int = 0,
                      max_output_chars: int = 65536, wait_timeout: float = 0.0) -> dict[str, Any]:
        from swerex.runtime.abstract import GetOperationRequest
        request = GetOperationRequest(session=session, operation_id=operation_id, cursor=cursor,
                                      max_output_chars=max_output_chars, wait_timeout=wait_timeout)
        result = self._call(self._runtime.get_operation(request), timeout=max(30, wait_timeout + 20))
        return self._dump_model(result)

    def interrupt_operation(self, operation_id: str, *, session: str = "main") -> dict[str, Any]:
        from swerex.runtime.abstract import InterruptOperationRequest
        request = InterruptOperationRequest(session=session, operation_id=operation_id)
        result = self._call(self._runtime.interrupt_operation(request), timeout=15)
        return self._dump_model(result)

    def send_input(self, operation_id: str, value: str, *, session: str = "main", sendline: bool = True) -> dict[str, Any]:
        from swerex.runtime.abstract import SendInputRequest
        request = SendInputRequest(session=session, operation_id=operation_id, input=value, sendline=sendline)
        result = self._call(self._runtime.send_input(request), timeout=15)
        return self._dump_model(result)

    def resize_terminal(self, *, session: str = "main", rows: int = 24, cols: int = 80) -> None:
        from swerex.runtime.abstract import ResizeTerminalRequest
        request = ResizeTerminalRequest(session=session, rows=rows, cols=cols)
        self._call(self._runtime.resize_terminal(request), timeout=15)

    def close_session(self, session: str = "main") -> None:
        from swerex.runtime.local import CloseSessionRequest
        try:
            self._call(self._runtime.close_session(CloseSessionRequest(session=session)), timeout=30)
        except Exception as exc:
            if not self._has_exception_named(exc, "SessionDoesNotExistError"):
                raise

    def upload_file(self, source_path: str, target_path: str) -> None:
        from swerex.runtime.local import UploadRequest
        self._call(self._runtime.upload(UploadRequest(source_path=source_path, target_path=target_path)), timeout=120)

    def detach(self) -> None:
        """Release the local reference; never call RemoteRuntime.close()."""
        self._runtime = None
