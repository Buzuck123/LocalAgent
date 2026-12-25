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
    })
    assert package.startswith("# Stage Context")
    assert len(calls) == 1
    serialized = calls[0][1]["content"]
    assert "Overall project goal" not in serialized
    assert "Web app" not in serialized


def test_context_builder_retries_empty_output_with_explicit_token_budget():
    calls = []

    def llm(messages, tools=None):
        calls.append(messages)
        if len(calls) == 1:
            return {"message": {"content": ""}}
        retry_instruction = messages[-1]["content"]
        assert "too large to fit the available output budget" in retry_instruction
        assert "maximum of 128 tokens" in retry_instruction
        return {"message": {"content": "# Stage Context\n\nUse the existing API."}}

    package = build_context_package(
        llm,
        "# Project\nAPI lives in src/api.py",
        {"description": "Add settings", "expected_result": "Settings saved"},
        token_budget=128,
    )

    assert package.startswith("# Stage Context")
    assert len(calls) == 2


def test_executor_knowledge_excludes_full_project_brief(tmp_path):
    project_knowledge.initialize(tmp_path, {
        "project_brief.md": "# Brief\\n\\nPRIVATE-ORIGINAL-GOAL and full roadmap",
        "architecture.md": "# Architecture\\n\\nCurrent module map",
        "contracts.md": "# Contracts\\n\\nCurrent API contract",
    })
    project_knowledge.save_handoff(
        tmp_path, "task-current", "step-1",
        "# Accepted Stage\\n\\nVerified current implementation",
    )
    project_knowledge.save_handoff(
        tmp_path, "task-current", "step-2",
        "# Reopened Stage\\n\\nStale implementation details",
    )
    project_knowledge.save_handoff(
        tmp_path, "another-task", "step-1",
        "# Other Task\\n\\nUnrelated project work",
    )
    context = project_knowledge.collect_executor_context_sources(
        tmp_path, task_id="task-current", accepted_stage_ids=["step-1"],
    )
    assert "PRIVATE-ORIGINAL-GOAL" not in context
    assert "full roadmap" not in context
    assert "Current module map" in context
    assert "Current API contract" in context
    assert "Verified current implementation" in context
    assert "Stale implementation details" not in context
    assert "Unrelated project work" not in context


def test_context_builder_prompt_avoids_repeating_stage_instructions():
    from agent.context_builder import SYSTEM_PROMPT

    assert "Do NOT restate" in SYSTEM_PROMPT
    assert "Do not generate a generic file-inspection checklist" in SYSTEM_PROMPT

def test_context_discovery_uses_clean_request_context():
    calls = []
    def llm(messages, tools=None):
        calls.append(messages)
        return {"message": {"content": "API is handled by src/api.py"}}
    answer = discover_context(llm, "# Architecture\nAPI module", "Where is API handled?")
    assert "src/api.py" in answer
    assert len(calls[0]) == 2
    assert "Where is API handled?" in calls[0][1]["content"]



def test_context_discovery_uses_the_task_pinned_planner_model(monkeypatch):
    import json
    from agent import core, db, project_knowledge, tools

    captured = {}
    monkeypatch.setattr(db, "get_task", lambda task_id: {
        "id": task_id,
        "project_id": "project-1",
        "checkpoint_json": json.dumps({"planner_model": "selected-planner"}),
    })
    monkeypatch.setattr(db, "get_project", lambda project_id: {
        "id": project_id, "root_path": "/tmp/project-1",
    })
    monkeypatch.setattr(
        project_knowledge, "collect_executor_context_sources",
        lambda root: "# Project Knowledge\n\nArchitecture facts.",
    )

    def fake_chat(messages, tools=None, reasoning=True, model=None, target_client=None):
        captured["model"] = model
        return {"message": {"content": "Relevant project context."}}

    monkeypatch.setattr(core, "_client_chat", fake_chat)
    result = tools._dispatch_tool_impl(
        "discover_project_context", {"query": "Where is the API?"},
        task_id="task-1",
    )

    assert result["answer"] == "Relevant project context."
    assert captured["model"] == "selected-planner"



def test_project_context_tool_availability_uses_shared_task_predicate():
    from agent import core

    linked_task = {"project_id": "project-1"}
    assert core._project_context_enabled_for_task(linked_task, "plan") is True
    assert core._project_context_enabled_for_task(linked_task, "simple") is False
    assert core._project_context_enabled_for_task({"project_id": None}, "plan") is False

    enabled = core.tools_for_task("", project_context_enabled=core._project_context_enabled_for_task(linked_task, "plan"))
    disabled = core.tools_for_task("", project_context_enabled=core._project_context_enabled_for_task(linked_task, "simple"))
    assert any(item["function"]["name"] == "discover_project_context" for item in enabled)
    assert all(item["function"]["name"] != "discover_project_context" for item in disabled)
