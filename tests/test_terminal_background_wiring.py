from types import SimpleNamespace

from agent import tools


def test_default_terminal_uses_single_facade_and_hides_operation_id(monkeypatch):
    calls = []

    class Manager:
        def terminal_command(self, conversation_id, command, *, timeout=None, idempotency_key=None):
            calls.append((conversation_id, command, timeout, idempotency_key))
            return {
                "_terminal_text": "still running\\n[Команда ещё выполняется.]",
                "operation_id": "remote-op-1", "state": "running", "exit_code": None,
            }

    monkeypatch.setattr("agent.sandbox_manager.sandbox_manager", Manager())
    result = tools.dispatch_tool(
        "terminal", {"command": "sleep 60", "timeout": None},
        conversation_id="conversation-1", idempotency_key="tool-operation-1",
    )
    assert result["operation_id"] == "remote-op-1"
    assert result["state"] == "running"
    assert result["_terminal_text"].startswith("still running")
    assert calls == [("conversation-1", "sleep 60", None, "tool-operation-1")]


def test_background_terminal_tool_is_registered_and_exposes_raw_process_fields():
    definition = next(
        item for item in tools.TOOL_DEFINITIONS
        if item["function"]["name"] == "run_terminal_background"
    )
    assert set(definition["function"]["parameters"]["properties"]) == {"command", "session_id", "timeout"}
    from agent.core import _model_visible_tool_result, _planner_executor_capabilities_prompt, _reviewer_tools_for_task
    raw = {
        "session_id": "bg_123", "operation_id": "op-123", "exit_code": 0,
        "cursor": 42, "stdout": "ready", "runtime_session": "internal-name",
    }
    assert _model_visible_tool_result("run_terminal_background", raw) == {
        "session_id": "bg_123", "operation_id": "op-123", "exit_code": 0,
        "cursor": 42, "stdout": "ready",
    }
    assert "run_terminal_background" in _planner_executor_capabilities_prompt({"checkpoint_json": "{}"})
    assert "run_terminal_background" in {
        item["function"]["name"] for item in _reviewer_tools_for_task({"checkpoint_json": "{}"})
    }


def test_background_terminal_dispatch_routes_to_manager(monkeypatch):
    calls = []

    class Manager:
        def run_terminal_background(self, conversation_id, command, **kwargs):
            calls.append((conversation_id, command, kwargs))
            return {"ok": True, "session_id": "bg-1", "state": "running"}

    monkeypatch.setattr("agent.sandbox_manager.sandbox_manager", Manager())
    result = tools.dispatch_tool(
        "run_terminal_background", {"command": "python -m http.server 8000"},
        conversation_id="conversation-bg", idempotency_key="tool-bg-1",
    )
    assert result["session_id"] == "bg-1"
    assert calls == [("conversation-bg", "python -m http.server 8000", {
        "session_id": None, "timeout": None, "idempotency_key": "tool-bg-1",
    })]


def test_background_terminal_runs_in_its_own_session_and_polls_incrementally(monkeypatch):
    from agent.sandbox_manager import SandboxManager

    records = {}
    runtime_calls = []

    class Runtime:
        def ensure_session(self, session):
            runtime_calls.append(("ensure", session))
            return True

        def run(self, command, *, session, timeout):
            runtime_calls.append(("run", session, command))
            return {"exit_code": 0, "timed_out": False}

        def start_operation(self, command, *, session, timeout=None, idempotency_key=None):
            runtime_calls.append(("start", session, command, idempotency_key))
            return {"operation_id": "remote-bg-op", "state": "running"}

        def get_operation(self, operation_id, **kwargs):
            runtime_calls.append(("poll", operation_id, kwargs["session"], kwargs["cursor"]))
            return {
                "state": "completed", "output": "server ready", "exit_code": 0,
                "next_cursor": 12, "started_at": 10.0, "finished_at": 11.5,
            }

    runtime = Runtime()
    monkeypatch.setattr("agent.sandbox_manager.db.get_background_terminal_session",
                        lambda cid, sid: records.get((cid, sid)))
    def upsert(cid, sid, runtime_session, operation_id, command, state, cursor):
        record = {
            "conversation_id": cid, "session_id": sid, "runtime_session": runtime_session,
            "operation_id": operation_id, "command": command, "state": state, "cursor": cursor,
        }
        records[(cid, sid)] = record
        return record
    monkeypatch.setattr("agent.sandbox_manager.db.upsert_background_terminal_session", upsert)
    def update(cid, sid, *, cursor=None, state=None):
        records[(cid, sid)]["cursor"] = cursor
        records[(cid, sid)]["state"] = state
    monkeypatch.setattr("agent.sandbox_manager.db.update_background_terminal_session", update)
    monkeypatch.setattr("agent.sandbox_manager.db.list_background_terminal_sessions", lambda cid: [])
    manager = SandboxManager(runtime_factory=lambda **kwargs: runtime,
                             command_runner=lambda *args, **kwargs: None)
    manager.get_runtime = lambda cid: runtime
    manager._ensure_network_proxy = lambda runtime, command, *, session="main": None

    result = manager.run_terminal_background(
        "conversation-bg", "python -m http.server 8000",
        idempotency_key="tool-operation-bg", wait_seconds=0,
    )
    assert result["state"] == "completed"
    assert result["exit_code"] == 0
    assert result["stdout"] == "server ready"
    assert result["cursor"] == 12
    assert result["duration_seconds"] == 1.5
    session = result["session_id"]
    assert session.startswith("bg_")
    runtime_session = "localagent_" + session.removeprefix("bg_")
    assert ("ensure", runtime_session) in runtime_calls
    assert ("run", runtime_session, "unset SWEREX_AUTH_TOKEN") in runtime_calls
    assert any(call[0] == "start" and call[1] == runtime_session for call in runtime_calls)
    assert any(call[0] == "poll" and call[2] == runtime_session for call in runtime_calls)
    assert all(call[1] != "main" for call in runtime_calls if call[0] in {"start", "poll"})


def test_background_terminal_unknown_session_lists_only_background_sessions(monkeypatch):
    from agent.sandbox_manager import SandboxManager

    class Runtime:
        pass

    monkeypatch.setattr("agent.sandbox_manager.db.get_background_terminal_session", lambda cid, sid: None)
    monkeypatch.setattr("agent.sandbox_manager.db.list_background_terminal_sessions", lambda cid: [
        {"session_id": "bg-one"}, {"session_id": "bg-two"},
    ])
    manager = SandboxManager(runtime_factory=lambda **kwargs: Runtime(),
                             command_runner=lambda *args, **kwargs: None)
    manager.get_runtime = lambda cid: Runtime()
    result = manager.run_terminal_background("conversation-bg", session_id="missing")
    assert result["ok"] is False
    assert result["available_sessions"] == ["bg-one", "bg-two"]


def test_terminal_tool_catalog_exposes_no_control_subtools():
    names = {item["function"]["name"] for item in tools.TOOL_DEFINITIONS}
    assert "terminal" in names
    assert not ({"terminal_start", "terminal_poll", "terminal_input",
                 "terminal_interrupt", "terminal_resize"} & names)


def test_agent_dispatch_routes_single_terminal_to_conversation(monkeypatch):
    from agent import core

    calls = []
    monkeypatch.setattr(core.db, "get_task", lambda tid: {"id": tid, "conversation_id": "cid"})
    monkeypatch.setattr(core.db, "record_debug_trace", lambda *args, **kwargs: None)
    monkeypatch.setattr(core, "dispatch_tool", lambda name, args, **kwargs: calls.append((name, kwargs)) or {"ok": True})
    result = core._dispatch_tool_for_task("terminal", {"command": "pwd"}, "task", "journal-id")
    assert result == {"ok": True}
    assert calls == [("terminal", {"conversation_id": "cid", "idempotency_key": "journal-id"})]


def test_background_operation_normalization_preserves_state_and_cursor():
    from agent.sandbox_manager import SandboxManager

    class Runtime:
        def get_operation(self, operation_id, **kwargs):
            return {
                "operation_id": operation_id, "state": "timed_out", "output": "partial output",
                "next_cursor": 14, "oldest_cursor": 0, "output_truncated": True,
                "exit_code": 124, "failure_reason": "time limit reached",
                "started_at": 10.0, "finished_at": 15.5,
            }

    manager = SandboxManager(runtime_factory=lambda **kwargs: Runtime(), command_runner=lambda *a, **k: None)
    manager.get_runtime = lambda cid: Runtime()
    result = manager.get_operation("conversation-3", "op-3", cursor=7)
    assert result["state"] == "timed_out"
    assert result["stdout"] == "partial output"
    assert result["stderr"] == "time limit reached"
    assert result["output_stream"] == "combined"
    assert result["timed_out"] is True
    assert result["duration_seconds"] == 5.5
    assert result["stdout_truncated"] is True
    assert result["cursor"] == 14


def test_agent_dispatch_routes_all_terminal_control_tools_to_conversation(monkeypatch):
    from agent import core

    calls = []
    monkeypatch.setattr(core.db, "get_task", lambda tid: {"id": tid, "conversation_id": "cid"})
    monkeypatch.setattr(core.db, "record_debug_trace", lambda *args, **kwargs: None)
    monkeypatch.setattr(core, "dispatch_tool", lambda name, args, **kwargs: calls.append((name, kwargs)) or {"ok": True})
    result = core._dispatch_tool_for_task("terminal_poll", {"operation_id": "op"}, "task", "journal-id")
    assert result == {"ok": True}
    assert calls == [("terminal_poll", {"conversation_id": "cid", "idempotency_key": "journal-id"})]


def test_persisted_running_operation_can_be_found_after_manager_restart(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from agent import db
    from agent.sandbox_manager import SandboxManager

    monkeypatch.setattr(db, "settings", SimpleNamespace(database_path=tmp_path / "ops.sqlite3"))
    db.init_db()
    conversation = db.create_conversation("recover op")
    task = db.create_task(conversation["id"], "long command")
    db.create_tool_operation("journal-1", task["id"], "terminal", {"command": "sleep 30"})
    db.complete_tool_operation("journal-1", {
        "operation_id": "remote-op", "state": "running", "background": True,
    })
    manager = SandboxManager(command_runner=lambda *a, **k: None)
    assert manager._find_persisted_active_operation(conversation["id"]) == "remote-op"


def test_persisted_running_operation_recovers_from_checkpoint_after_result_cleanup(monkeypatch, tmp_path):
    import json
    from types import SimpleNamespace
    from agent import db
    from agent.sandbox_manager import SandboxManager

    monkeypatch.setattr(db, "settings", SimpleNamespace(database_path=tmp_path / "ops-checkpoint.sqlite3"))
    db.init_db()
    conversation = db.create_conversation("recover checkpoint operation")
    task = db.create_task(conversation["id"], "long command")
    db.create_tool_operation("journal-2", task["id"], "terminal", {"command": "npm install"})
    db.complete_tool_operation("journal-2", {
        "operation_id": "remote-op-2", "state": "waiting_input", "cursor": 19,
    })
    checkpoint = {
        "messages": [{
            "role": "tool", "tool_name": "terminal",
            "_event_id": "tool-operation:journal-2", "content": "Ok to proceed? (y)",
            "_localagent_internal": {
                "operation_id": "remote-op-2", "state": "waiting_input", "cursor": 19,
                "_terminal_output": "Ok to proceed? (y)", "_terminal_command": "npm install",
            },
        }],
    }
    with db.connect() as con:
        con.execute("UPDATE tool_operations SET result_json=NULL WHERE operation_id=?", ("journal-2",))
        con.execute("UPDATE tasks SET checkpoint_json=? WHERE id=?", (json.dumps(checkpoint), task["id"]))

    manager = SandboxManager(command_runner=lambda *a, **k: None)
    recovered = manager._find_persisted_active_operation_details(conversation["id"])
    assert recovered["operation_id"] == "remote-op-2"
    assert recovered["state"] == "waiting_input"
    assert recovered["cursor"] == 19
    assert recovered["_terminal_command"] == "npm install"


def test_single_terminal_result_is_classified_without_controller_polling():
    from agent.core import _tool_result_is_successful

    result = {
        "_terminal_text": "partial transcript\\n[Команда ещё выполняется.]",
        "operation_id": "op-live", "state": "running", "cursor": 12,
    }
    assert _tool_result_is_successful(result) is True
    # A non-zero shell exit code is still a usable terminal result for the model to interpret.
    assert _tool_result_is_successful({
        "_terminal_text": "command output", "state": "completed", "exit_code": 7,
    }) is True
    assert _tool_result_is_successful({
        "state": "failed", "failure_reason": "spawn error",
    }) is False



def test_mid_operation_proxy_failure_triggers_health_recheck_not_command_replay(monkeypatch):
    from agent.sandbox_manager import SandboxManager

    class Runtime:
        def __init__(self):
            self.polls = 0
        def get_operation(self, operation_id, **kwargs):
            self.polls += 1
            return {"operation_id": operation_id, "state": "completed", "output": "E: 503 Forwarding failure",
                    "exit_code": 100, "started_at": 1.0, "finished_at": 2.0}

    runtime = Runtime()
    manager = SandboxManager(command_runner=lambda *a, **k: None)
    manager._uses_default_runner = True
    manager.get_runtime = lambda cid: runtime
    manager._proxy_manager.ensure = lambda network, force=False: {"state": "ready"}
    manager._probe_proxy_from_sandbox = lambda runtime: {"state": "online", "external_internet": True}
    result = manager.get_operation("conversation", "operation")
    assert result["exit_code"] == 100
    assert result["proxy_recovery"]["recovered"] is True
    assert result["proxy_recovery"]["command_retried"] is False
    assert runtime.polls == 1


def test_non_network_command_failure_does_not_trigger_proxy_recovery():
    from agent.sandbox_manager import SandboxManager

    class Runtime:
        def get_operation(self, operation_id, **kwargs):
            return {"operation_id": operation_id, "state": "completed", "output": "syntax error",
                    "exit_code": 2}

    manager = SandboxManager(command_runner=lambda *a, **k: None)
    manager._uses_default_runner = True
    manager.get_runtime = lambda cid: Runtime()
    manager._proxy_manager.ensure = lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("unexpected recovery"))
    result = manager.get_operation("conversation", "operation")
    assert "proxy_recovery" not in result


def test_terminal_internal_metadata_is_hidden_from_model_but_kept_for_acceptance():
    import json
    from agent.core import _build_tool_messages
    payload = {
        "ok": True,
        "result": {
            "_terminal_text": "created file\\n",
            "_terminal_output": "created file\\n",
            "_terminal_command": "touch result.txt",
            "operation_id": "internal-op",
            "state": "completed",
            "exit_code": 0,
        },
    }
    message = _build_tool_messages("terminal", json.dumps(payload))[0]
    assert message["content"] == "created file\\n"
    assert "operation_id" not in message["content"]
    assert message["_localagent_internal"]["operation_id"] == "internal-op"
    assert message["_localagent_internal"]["exit_code"] == 0


def test_background_terminal_disables_interactive_git_pager():
    from agent.sandbox_manager import SandboxManager

    class Runtime:
        def __init__(self):
            self.command = None
        def start_operation(self, command, **kwargs):
            self.command = command
            return {"operation_id": "op-pager", "state": "running"}

    runtime = Runtime()
    manager = SandboxManager(command_runner=lambda *args, **kwargs: None)
    manager.get_runtime = lambda conversation_id: runtime
    manager.ensure_session_idle = lambda conversation_id: None
    manager._ensure_network_proxy = lambda runtime, command: None

    result = manager.start_operation("conversation", "git log --oneline")

    assert result["operation_id"] == "op-pager"
    assert runtime.command.startswith(
        "export GIT_PAGER=cat PAGER=cat GIT_TERMINAL_PROMPT=0\n"
    )
    assert runtime.command.endswith("git log --oneline")


def test_internal_terminal_execution_disables_interactive_git_pager(monkeypatch):
    from agent.sandbox_manager import SandboxManager

    class Runtime:
        def __init__(self):
            self.command = None
        def run(self, command, **kwargs):
            self.command = command
            return {"stdout": "commit list", "stderr": "", "exit_code": 0, "timed_out": False}

    runtime = Runtime()
    manager = SandboxManager(command_runner=lambda *args, **kwargs: None)
    manager.get_runtime = lambda conversation_id: runtime
    manager.ensure_session_idle = lambda conversation_id: None
    manager._ensure_network_proxy = lambda runtime, command: None
    monkeypatch.setattr("agent.sandbox_manager.db.update_sandbox_status", lambda *args, **kwargs: None)
    monkeypatch.setattr("agent.sandbox_manager.db.get_sandbox", lambda *args, **kwargs: {})

    result = manager.execute("conversation", "git log --oneline")

    assert result["exit_code"] == 0
    assert runtime.command.startswith(
        "export GIT_PAGER=cat PAGER=cat GIT_TERMINAL_PROMPT=0\n"
    )
