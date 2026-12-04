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
