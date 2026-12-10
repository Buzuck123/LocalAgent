import pytest
from pathlib import Path

from agent import db


def test_project_registry_and_task_linkage(tmp_path, monkeypatch):
    database = tmp_path / "localagent.sqlite"
    monkeypatch.setattr(db, "settings", type("TestSettings", (), {"database_path": database})())
    db.init_db()
    cid = db.create_conversation()["id"]
    project = db.create_project("Demo", str(tmp_path / "project-root"), container_root="/host-workspace/projects/demo")
    task = db.create_task(cid, "Continue Demo", project_id=project["id"])
    assert task["project_id"] == project["id"]
    assert db.get_project(project["id"])["root_path"] == str(tmp_path / "project-root")
    assert db.get_task_project(task["id"])["id"] == project["id"]
    assert project["id"] in [item["id"] for item in db.list_projects_for_conversation(cid)]


def test_task_creation_rejects_unknown_project(tmp_path, monkeypatch):
    database = tmp_path / "localagent.sqlite"
    monkeypatch.setattr(db, "settings", type("TestSettings", (), {"database_path": database})())
    db.init_db()
    cid = db.create_conversation()["id"]
    with pytest.raises(ValueError, match="Unknown or inactive project"):
        db.create_task(cid, "Task", project_id="missing-project")



def test_orphan_project_cleanup_is_scoped_old_and_registry_aware(tmp_path, monkeypatch):
    import os
    import time
    from types import SimpleNamespace

    workspace = tmp_path / "workspace"
    database = tmp_path / "agent.sqlite"
    monkeypatch.setattr(
        db, "settings",
        SimpleNamespace(database_path=database, workspace_path=workspace),
    )
    db.init_db()
    cid = db.create_conversation()["id"]
    registered_root = workspace / "work" / "projects" / "registered"
    registered = db.create_project(
        "Keep me", str(registered_root), project_id="11111111-1111-4111-8111-111111111111"
    )
    root = workspace / "work" / "projects"
    registered_dir = root / registered["id"]
    stale_dir = root / "22222222-2222-4222-8222-222222222222"
    recent_dir = root / "33333333-3333-4333-8333-333333333333"
    registered_dir.mkdir(parents=True)
    stale_dir.mkdir(parents=True)
    recent_dir.mkdir(parents=True)
    (stale_dir / "old.txt").write_text("orphan", encoding="utf-8")
    old = time.time() - 31 * 24 * 60 * 60
    os.utime(stale_dir, (old, old))
    os.utime(stale_dir / "old.txt", (old, old))

    preview = db.cleanup_orphaned_project_directories(dry_run=True)
    assert preview["candidates"] == [stale_dir.name]
    assert stale_dir.exists()
    assert registered_dir.exists()
    assert recent_dir.exists()

    result = db.cleanup_orphaned_project_directories(dry_run=False)
    assert result["removed"] == [stale_dir.name]
    assert not stale_dir.exists()
    assert registered_dir.exists()
    assert recent_dir.exists()



def test_project_display_name_uses_planner_goal_and_is_concise():
    from agent.core import _project_display_name

    assert _project_display_name(
        {"goal": "Создай веб-приложение для учёта семейного бюджета"},
        "Сделай что-нибудь",
    ) == "Веб-приложение для учёта семейного бюджета"
    long_name = _project_display_name(
        {"goal": "Разработай " + "очень большой проект " * 10},
        "",
    )
    assert len(long_name) <= 69



def test_project_workspace_migrates_uuid_directory_to_readable_name(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from agent import core

    workspace = tmp_path / "workspace"
    database = tmp_path / "agent.sqlite"
    monkeypatch.setattr(
        db, "settings",
        SimpleNamespace(database_path=database, workspace_path=workspace),
    )
    monkeypatch.setattr(
        core, "settings",
        SimpleNamespace(workspace_path=workspace),
    )
    db.init_db()
    cid = db.create_conversation()["id"]
    project_id = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"
    old_root = workspace / "work" / "projects" / project_id
    old_root.mkdir(parents=True)
    (old_root / "important.txt").write_text("keep", encoding="utf-8")
    project = db.create_project(
        "Веб-приложение для бюджета",
        str(old_root),
        project_id=project_id,
        container_root=f"/host-workspace/projects/{project_id}",
    )
    task = db.create_task(cid, "Продолжить разработку", project_id=project_id)

    new_container_root = core._task_project_root(task["id"])
    updated = db.get_project(project_id)

    assert new_container_root.startswith("/host-workspace/projects/веб-приложение-для-бюджета-")
    assert updated["container_root"] == new_container_root
    assert Path(updated["root_path"]).is_dir()
    assert (Path(updated["root_path"]) / "important.txt").read_text(encoding="utf-8") == "keep"
    assert not old_root.exists()


def test_legacy_task_workspace_moves_to_readable_task_directory(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from agent import core
    import uuid

    workspace = tmp_path / "workspace"
    monkeypatch.setattr(
        core, "settings",
        SimpleNamespace(workspace_path=workspace),
    )
    task_id = str(uuid.uuid4())
    legacy = workspace / "work" / "work" / task_id
    legacy.mkdir(parents=True)
    (legacy / "result.txt").write_text("keep", encoding="utf-8")

    target = core._task_workspace_host_root(
        {"user_message": "Подготовить набор данных"}, task_id
    )

    assert target.parent.name == "tasks"
    assert target.name.startswith("подготовить-набор-данных-")
    assert (target / "result.txt").read_text(encoding="utf-8") == "keep"
    assert not legacy.exists()
