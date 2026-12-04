import pytest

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
