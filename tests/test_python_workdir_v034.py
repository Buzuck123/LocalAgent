import base64
from types import SimpleNamespace

import pytest

from agent import tools


@pytest.fixture
def publish_environment(tmp_path, monkeypatch):
    from agent import config, sandbox_manager as sandbox_module

    root = tmp_path / "workspace"
    root.mkdir()
    monkeypatch.setattr(config, "settings", SimpleNamespace(workspace_path=root.resolve()))
    payload = b"verified result\\n"

    class FakeSandboxManager:
        def execute(self, conversation_id, command, **kwargs):
            assert conversation_id == "conversation-1"
            if "stat -c" in command:
                return {"exit_code": 0, "stdout": f"{len(payload)}\\n"}
            if "base64 -w0" in command:
                return {"exit_code": 0, "stdout": base64.b64encode(payload).decode("ascii")}
            raise AssertionError(f"Unexpected sandbox command: {command}")

    monkeypatch.setattr(sandbox_module, "sandbox_manager", FakeSandboxManager())
    return root, payload


def test_publish_file_from_container_to_downloads(publish_environment):
    root, payload = publish_environment

    result = tools.dispatch_tool(
        "publish_file", {"source_path": "/work/result.txt"},
        conversation_id="conversation-1",
    )

    assert result["published"] is True
    assert result["path"] == "downloads/result.txt"
    assert result["filename"] == "result.txt"
    assert result["bytes_written"] == len(payload)
    assert (root / result["path"]).read_bytes() == payload


def test_publish_file_never_overwrites_existing_download(publish_environment):
    root, payload = publish_environment
    downloads = root / "downloads"
    downloads.mkdir()
    (downloads / "result.txt").write_bytes(b"original")

    result = tools.dispatch_tool(
        "publish_file", {"source_path": "/work/result.txt"},
        conversation_id="conversation-1",
    )

    assert result["filename"] == "result (1).txt"
    assert (downloads / "result.txt").read_bytes() == b"original"
    assert (downloads / result["filename"]).read_bytes() == payload


def test_publish_file_requires_conversation_scoped_sandbox():
    with pytest.raises(ValueError, match="conversation-scoped sandbox"):
        tools.dispatch_tool("publish_file", {"source_path": "/work/result.txt"})


def test_current_file_tools_replace_old_python_and_workspace_copy_tools():
    definitions = {item["function"]["name"]: item["function"] for item in tools.TOOL_DEFINITIONS}
    terminal = definitions["terminal"]["parameters"]
    timeout = terminal["properties"]["timeout"]
    assert timeout["minimum"] == 1 and timeout["maximum"] == 600
    assert "command" in terminal["properties"] and "required" not in terminal
    assert "publish_file" in definitions
    assert "load_file_for_model" in definitions
    assert not {"run_python", "copy_file", "publish_workspace_file", "read_file", "write_file", "create_directory"} & set(definitions)


def test_tool_activity_shows_published_download():
    from agent import core

    summary = core._tool_activity_summary(
        "publish_file",
        {"source_path": "/work/report.xlsx"},
        {"published": True, "path": "downloads/report.xlsx", "filename": "report.xlsx",
         "download_url": "/api/files/report.xlsx", "bytes_written": 1024},
    )
    assert "publish_file" in summary
    assert "downloads/report.xlsx" in summary
    assert "1024" in summary
