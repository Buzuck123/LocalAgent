from agent.planning import verify_acceptance_check, verify_acceptance_check_state
from agent.tools import _task_work_directory


def test_legacy_work_file_receipt_can_still_be_read_for_migration(tmp_path):
    task_id = "task-test-legacy"
    work_dir, _ = _task_work_directory(tmp_path, task_id)
    output = work_dir / "result.csv"
    output.write_text("name,value\nA,1\n", encoding="utf-8")
    check = {"type": "file_contains", "path": "/work/result.csv", "text": "A,1"}
    args = {"path": "/work/result.csv", "content": "name,value\nA,1\n"}
    result = {"path": "/work/result.csv", "bytes_written": output.stat().st_size}
    assert verify_acceptance_check(check, "write_file", args, result, tmp_path, task_id)
    assert verify_acceptance_check_state(check, tmp_path, [], task_id)


def test_legacy_work_python_receipt_is_not_used_for_new_stage_acceptance(tmp_path):
    task_id = "task-test-python"
    work_dir, _ = _task_work_directory(tmp_path, task_id)
    script = work_dir / "script.py"
    script.write_text("assert 1 + 1 == 2\n", encoding="utf-8")
    check = {"type": "python_tests_passed", "path": "/work/script.py"}
    result = {"script": "/work/script.py", "exit_code": 0, "timed_out": False}
    assert verify_acceptance_check(check, "run_python", {"path": "/work/script.py"}, result, tmp_path, task_id)
