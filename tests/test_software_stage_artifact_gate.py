from agent.core import (
    _assistant_response_has_usable_output,
    _project_has_source_artifacts,
    _software_stage_requires_source_artifacts,
)


def test_reasoning_only_response_is_not_usable_executor_output():
    assert not _assistant_response_has_usable_output({
        "role": "assistant", "content": "", "thinking": "long reasoning",
    })
    assert _assistant_response_has_usable_output({
        "role": "assistant", "content": "Implemented the stage.",
    })
    assert _assistant_response_has_usable_output({
        "role": "assistant", "content": "", "tool_calls": [{"id": "call-1"}],
    })


def test_implementation_stage_of_software_goal_requires_source_artifacts():
    assert _software_stage_requires_source_artifacts(
        "Create a 2D zombie survival game",
        {
            "description": "Project scaffolding, core engine, and configuration data",
            "expected_result": "Working game foundation",
        },
    )
    assert not _software_stage_requires_source_artifacts(
        "Research options for a new game",
        {"description": "Compare rendering engines", "expected_result": "Research report"},
    )


def test_project_source_artifact_scan_ignores_metadata_and_generated_files(tmp_path):
    metadata = tmp_path / ".localagent" / "knowledge"
    metadata.mkdir(parents=True)
    (metadata / "architecture.md").write_text("Architecture", encoding="utf-8")
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "config").write_text("metadata", encoding="utf-8")
    (tmp_path / "node_modules" / "dependency").mkdir(parents=True)
    (tmp_path / "node_modules" / "dependency" / "index.js").write_text("ignored", encoding="utf-8")

    assert not _project_has_source_artifacts(tmp_path)

    source = tmp_path / "src" / "main.js"
    source.parent.mkdir()
    source.write_text("console.log('game');", encoding="utf-8")
    assert _project_has_source_artifacts(tmp_path)
