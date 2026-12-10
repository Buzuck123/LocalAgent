    agent._run_task(task["id"], core.TaskControl())

    assert len(dispatched) == 1, updates
    assert dispatched[0][0] == "terminal"
    assert dispatched[0][1]["command"] == "printf test > result.txt"
    assert len(chat_calls) == 1
    assert any(u.get("status") == "completed" for u in updates)