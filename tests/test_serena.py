import json
import os
import subprocess
import threading
from pathlib import Path
from types import SimpleNamespace

from agent import config, tools
from agent.serena import ROLE_TOOLS, SerenaClient, SerenaManager
from agent.context_builder import build_context_package


def test_serena_role_tool_filtering_preserves_original_schemas():
    client = SerenaClient("/tmp/project")
    client.start = lambda: None
    names = sorted(ROLE_TOOLS["planner"] | {"read_file", "execute_shell_command"})
    client._tools = {
        name: {
            "name": name,
            "description": f"Original description for {name}",
            "inputSchema": {
                "type": "object",
                "properties": {"relative_path": {"type": "string"}},
                "required": ["relative_path"],
            },
        }
        for name in names
    }

    assert len(ROLE_TOOLS["planner"]) == 14
    planner = client.list_tools("planner")
    executor = client.list_tools("executor")
    builder = client.list_tools("context_builder")

    assert {item["function"]["name"] for item in planner} == ROLE_TOOLS["planner"]
    assert {item["function"]["name"] for item in executor} == ROLE_TOOLS["executor"]
    assert {item["function"]["name"] for item in builder} == ROLE_TOOLS["context_builder"]
    assert all("read_file" not in {item["function"]["name"] for item in group}
               for group in (planner, executor, builder))
    definition = next(item for item in planner if item["function"]["name"] == "find_symbol")
    assert definition["function"]["description"] == "Original description for find_symbol"
    assert definition["function"]["parameters"]["required"] == ["relative_path"]


def test_serena_path_mapping_uses_existing_workspace_resolver(tmp_path, monkeypatch):
    work_root = tmp_path / "work"
    project_root = work_root / "projects" / "sample"
    project_root.mkdir(parents=True)
    (project_root / "src").mkdir()
    source = project_root / "src" / "main.py"
    source.write_text("pass\n", encoding="utf-8")

    monkeypatch.setattr(config, "settings", SimpleNamespace(workspace_path=tmp_path))
    monkeypatch.setattr(tools, "settings", SimpleNamespace(workspace_path=tmp_path))

    mapped = SerenaClient._to_serena_path("/host-workspace/projects/sample/src/main.py")
    assert mapped == str(source.resolve())
    restored = SerenaClient._to_model_path(str(source.resolve()))
    assert restored == "/host-workspace/projects/sample/src/main.py"

    client = SerenaClient(project_root)
    mapped_result = client._map_result_paths({
        "relative_path": "src/main.py",
        "content": [{"type": "text", "text": '{"relative_path": "src/main.py"}'}],
    })
    assert mapped_result["relative_path"] == "/host-workspace/projects/sample/src/main.py"
    assert '"relative_path": "/host-workspace/projects/sample/src/main.py"' in mapped_result["content"][0]["text"]


def test_serena_manager_reuses_and_closes_task_client():
    class FakeClient:
        def __init__(self, root):
            self.project_root = Path(root)
            self.closed = False

        def close(self):
            self.closed = True

    manager = SerenaManager(client_factory=FakeClient)
    first = manager.get("task-1", "/tmp/project")
    second = manager.get("task-1", "/tmp/project")
    assert first is second

    manager.close_task("task-1")
    assert first.closed
    replacement = manager.get("task-1", "/tmp/project")
    assert replacement is not first
    manager.close_all()
    assert replacement.closed



def test_optional_symbol_diagnostics_are_enabled_without_fixed_tools(tmp_path):
    project_root = tmp_path / "project"
    config_dir = project_root / ".serena"
    config_dir.mkdir(parents=True)
    config_path = config_dir / "project.yml"
    config_path.write_text(
        "project_name: sample\nfixed_tools: []\nincluded_optional_tools: []\n",
        encoding="utf-8",
    )

    client = SerenaClient(project_root)
    assert client._enable_optional_diagnostic_tool() is True
    updated = config_path.read_text(encoding="utf-8")
    assert "get_diagnostics_for_symbol" in updated
    assert "fixed_tools: []" in updated


def test_optional_symbol_diagnostics_do_not_override_fixed_tools(tmp_path):
    project_root = tmp_path / "project"
    config_dir = project_root / ".serena"
    config_dir.mkdir(parents=True)
    config_path = config_dir / "project.yml"
    original = "project_name: sample\nfixed_tools: [find_symbol]\nincluded_optional_tools: []\n"
    config_path.write_text(original, encoding="utf-8")

    client = SerenaClient(project_root)
    assert client._enable_optional_diagnostic_tool() is False
    assert config_path.read_text(encoding="utf-8") == original



def test_context_builder_uses_read_only_serena_tools():
    tool_definitions = [{
        "type": "function",
        "function": {
            "name": "find_symbol",
            "description": "Find a symbol",
            "parameters": {"type": "object", "properties": {"name_path": {"type": "string"}}},
        },
    }]
    calls = []
    observed_tools = []

    def llm_call(messages, tools_arg):
        observed_tools.append(tools_arg)
        if not calls:
            calls.append("requested")
            return {
                "message": {
                    "tool_calls": [{
                        "id": "call-1",
                        "function": {
                            "name": "find_symbol",
                            "arguments": {"name_path": "InputHandler"},
                        },
                    }],
                },
            }
        assert "Serena Instructions Manual" in messages[0]["content"]
        assert any(message.get("role") == "tool" for message in messages)
        return {"message": {"content": "Relevant symbol: InputHandler."}}

    executed = []
    package = build_context_package(
        llm_call,
        "Architecture: input is handled by a controller.",
        {"description": "Inspect input handling", "task_prompt": "Find the input handler."},
        tool_definitions=tool_definitions,
        tool_executor=lambda name, args: executed.append((name, args)) or {"symbol": "InputHandler"},
        serena_instructions="Use semantic navigation.",
    )

    assert package == "Relevant symbol: InputHandler."
    assert executed == [("find_symbol", {"name_path": "InputHandler"})]
    assert observed_tools == [tool_definitions, tool_definitions]



def test_serena_client_performs_mcp_stdio_handshake_and_tool_call(tmp_path):
    class FakeProcess:
        def __init__(self):
            client_read, client_write = os.pipe()
            server_read, server_write = os.pipe()
            self.stdin = os.fdopen(client_write, "wb", buffering=0)
            self.stdout = os.fdopen(server_read, "rb", buffering=0)
            self._exit_code = None

            def serve():
                with os.fdopen(client_read, "rb") as requests:
                    for line in requests:
                        request = json.loads(line.decode("utf-8"))
                        method = request.get("method")
                        if "id" not in request:
                            continue
                        if method == "initialize":
                            result = {"protocolVersion": "2024-11-05", "capabilities": {}}
                        elif method == "tools/list":
                            result = {"tools": [
                                {"name": "initial_instructions", "description": "Manual", "inputSchema": {"type": "object", "properties": {}}},
                                {"name": "find_symbol", "description": "Find a symbol", "inputSchema": {"type": "object", "properties": {"name_path": {"type": "string"}}}},
                                {"name": "get_diagnostics_for_symbol", "description": "Symbol diagnostics", "inputSchema": {"type": "object", "properties": {}}},
                            ]}
                        elif method == "tools/call":
                            tool_name = request["params"]["name"]
                            result = {"content": [{"type": "text", "text": "Serena manual" if tool_name == "initial_instructions" else "Symbol found"}]}
                        else:
                            result = {}
                        response = {"jsonrpc": "2.0", "id": request["id"], "result": result}
                        os.write(server_write, json.dumps(response).encode("utf-8") + b"\\n")
                self._exit_code = 0
                os.close(server_write)

            self._thread = threading.Thread(target=serve, daemon=True)
            self._thread.start()

        def poll(self):
            return self._exit_code

        def wait(self, timeout=None):
            self._thread.join(timeout)
            if self._thread.is_alive():
                raise subprocess.TimeoutExpired("fake-serena", timeout)
            return self._exit_code

        def terminate(self):
            self.stdin.close()

        def kill(self):
            self.stdin.close()

    project_root = tmp_path / "project"
    project_root.mkdir()
    client = SerenaClient(project_root, command="/bin/true", popen=lambda *args, **kwargs: FakeProcess())

    definitions = client.list_tools("planner")
    assert [item["function"]["name"] for item in definitions] == [
        "find_symbol", "get_diagnostics_for_symbol",
    ]
    assert client.initial_instructions == "Serena manual"
    result = client.call_tool("find_symbol", {"name_path": "InputHandler"})
    assert result["content"][0]["text"] == "Symbol found"
    client.close()
    assert not client.running
