from pathlib import Path

from agent import project_knowledge
from agent.context_builder import build_context_package
from agent.context_discovery import discover_context


def test_project_knowledge_initializes_markdown_and_manifest(tmp_path):
    root = project_knowledge.initialize(tmp_path, {
        "project_brief.md": "# Brief\n\nPersistent project goal.\n",
    })
    assert (root / "project_brief.md").read_text().startswith("# Brief")
    assert (root / "architecture.md").is_file()
    assert (root / "contracts.md").is_file()
    assert (root / "decisions.md").is_file()
    assert (root / "manifest.md").is_file()
    assert (root / "handoffs").is_dir()


def test_only_selected_knowledge_documents_are_replaced(tmp_path):
    project_knowledge.initialize(tmp_path)
    old_contracts = (project_knowledge.knowledge_root(tmp_path) / "contracts.md").read_text()
    project_knowledge.apply_document_updates(tmp_path, {
        "architecture.md": "# Architecture Map\n\nNew module.\n",
    })
    assert "New module" in (project_knowledge.knowledge_root(tmp_path) / "architecture.md").read_text()
    assert (project_knowledge.knowledge_root(tmp_path) / "contracts.md").read_text() == old_contracts


def test_handoff_is_saved_under_project_knowledge(tmp_path):
    project_knowledge.initialize(tmp_path)
    path = project_knowledge.save_handoff(tmp_path, "task-1", "stage-2", "# Accepted handoff\n\nAPI added.")
    assert path.is_file()
    assert "API added" in path.read_text()
    assert "task_task-1_stage_stage-2.md" in (project_knowledge.knowledge_root(tmp_path) / "manifest.md").read_text()


def test_context_builder_uses_isolated_llm_call_and_returns_markdown():
    calls = []
    def llm(messages, tools=None):
        calls.append(messages)
        assert len(messages) == 2
        assert messages[0]["role"] == "system"
        return {"message": {"content": "# Stage Context\n\nUse the existing API."}}
    package = build_context_package(llm, "# Project\nAPI lives in src/api.py", {
        "description": "Add settings", "expected_result": "Settings saved"
    }, "Web app")
    assert package.startswith("# Stage Context")
    assert len(calls) == 1


def test_context_discovery_uses_clean_request_context():
    calls = []
    def llm(messages, tools=None):
        calls.append(messages)
        return {"message": {"content": "API is handled by src/api.py"}}
    answer = discover_context(llm, "# Architecture\nAPI module", "Where is API handled?")
    assert "src/api.py" in answer
    assert len(calls[0]) == 2
    assert "Where is API handled?" in calls[0][1]["content"]
