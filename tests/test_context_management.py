import json


def test_compaction_trigger_uses_actual_usage_not_projected_growth():
    from agent.core import _context_compaction_required

    stats = {"usage_ratio": 0.7375, "projected_ratio": 0.8087}
    assert _context_compaction_required(stats, 0.80) is False
    assert _context_compaction_required(stats, 0.73) is True


def test_post_compaction_guard_checks_physical_capacity_not_compaction_threshold():
    from agent.core import _post_compaction_context_unsafe

    assert _post_compaction_context_unsafe({"projected_ratio": 0.75}, 0.70) is False
    assert _post_compaction_context_unsafe({"projected_ratio": 0.99}, 0.95) is False
    assert _post_compaction_context_unsafe({"projected_ratio": 1.01}, 0.70) is True


def test_pending_ask_model_answer_is_delivered_after_compaction_when_it_fits(monkeypatch):
    import json
    from agent import core

    monkeypatch.setattr(core, "_model_context_budget", lambda model, checkpoint: (10000, 512))
    monkeypatch.setattr(core, "_remaining_context_char_budget", lambda *args, **kwargs: 500)
    monkeypatch.setattr(
        core, "context_growth_forecast",
        lambda messages, limit, expected_output_tokens=None, model=None, **kwargs: {"projected_ratio": 0.5},
    )
    operation_id = "operation-123"
    result_id = "tr_1234567890abcdef"
    placeholder = json.dumps({"ok": True, "result": {"answer": "pending"}})
    messages = [{
        "role": "tool", "tool_name": "ask_model", "content": placeholder,
        "_event_id": f"tool-operation:{operation_id}",
    }]
    state = {
        "context_compactions": 1,
        "pending_ask_model_results": [{
            "operation_id": operation_id,
            "before_compactions": 0,
            "result_id": result_id,
            "arguments": {"prompt": "Explain"},
            "result": {"ok": True, "answer": "A complete auxiliary answer."},
        }],
        "raw_tool_result_archive": {result_id: placeholder},
        "tool_result_archive": {result_id: placeholder},
    }

    stats = core._finalize_pending_ask_model_result(
        state, messages, "executor-model", {}, {"role": "system", "content": "tools"},
    )

    delivered = json.loads(messages[0]["content"])
    assert delivered["ok"] is True
    assert delivered["result"]["answer"] == "A complete auxiliary answer."
    assert state["raw_tool_result_archive"][result_id] == messages[0]["content"]
    assert json.loads(state["tool_result_archive"][result_id])["content"] == messages[0]["content"]
    assert "pending_ask_model_results" not in state
    assert stats["projected_ratio"] == 0.5


def test_pending_ask_model_returns_short_error_when_answer_still_does_not_fit(monkeypatch):
    import json
    from agent import core

    monkeypatch.setattr(core, "_model_context_budget", lambda model, checkpoint: (10000, 512))
    monkeypatch.setattr(core, "_remaining_context_char_budget", lambda *args, **kwargs: 10)
    monkeypatch.setattr(
        core, "context_growth_forecast",
        lambda messages, limit, expected_output_tokens=None, model=None, **kwargs: {"projected_ratio": 0.5},
    )
    operation_id = "operation-456"
    result_id = "tr_abcdef0123456789"
    messages = [{
        "role": "tool", "tool_name": "ask_model", "content": "placeholder",
        "_event_id": f"tool-operation:{operation_id}",
    }]
    state = {
        "context_compactions": 1,
        "pending_ask_model_results": [{
            "operation_id": operation_id,
            "before_compactions": 0,
            "result_id": result_id,
            "arguments": {"prompt": "Explain"},
            "result": {"ok": True, "answer": "This answer is too long to fit."},
        }],
        "raw_tool_result_archive": {},
        "tool_result_archive": {},
    }

    core._finalize_pending_ask_model_result(
        state, messages, "executor-model", {}, {"role": "system", "content": "tools"},
    )

    delivered = json.loads(messages[0]["content"])
    assert delivered["ok"] is False
    assert delivered["result"]["error"] == (
        "ask_model could not be executed because the available context capacity is insufficient."
    )


def test_tool_result_budget_uses_physical_capacity_above_compaction_threshold(monkeypatch):
    from agent import core

    monkeypatch.setattr(core, "estimate_tokens", lambda messages, model=None: 8500)
    monkeypatch.setattr(core, "_estimate_context_media_tokens", lambda messages: 0)

    available = core._remaining_context_token_budget(
        [{"role": "user", "content": "history"}],
        10000,
        "test-model",
        response_reserve_tokens=512,
    )
    assert available == 860


from agent.context import (compact_messages, estimate_tokens, retrieve_tool_result_fragment,
                           ensure_event_ids, deduplicate_event_ids, context_growth_forecast)


def test_llm_compaction_does_not_run_fact_coverage_acceptance(monkeypatch):
    from agent import core

    monkeypatch.setattr(core, "_client_chat", lambda *a, **k: {"message": {"content": "Only a short high-level summary."}})
    source = "[LOCAL_AGENT_CONTEXT_SUMMARY_V3]\nheader\nA fact that the model summary omits."
    result = core._compact_context_summary_with_llm("goal", source)
    assert result == "Compacted working state (LLM compaction):\nOnly a short high-level summary."


def test_event_deduplication_is_applied_during_compaction():
    messages = [
        {"role": "system", "content": "base"},
        {"role": "user", "content": "goal", "_event_id": "goal"},
        {"role": "tool", "tool_name": "terminal", "content": "old", "_event_id": "same-event"},
        {"role": "tool", "tool_name": "terminal", "content": "new", "_event_id": "same-event"},
    ]
    compacted, summary, archived = compact_messages(
        messages, goal="goal", goal_event_id="goal", keep_recent=0,
    )
    assert "new" in summary
    assert "old" not in summary
    assert len([m for m in archived if m.get("_event_id") == "same-event"]) == 1

def test_context_compaction_keeps_system_goal_and_recent_tool_pair():
    messages = [
        {"role": "system", "content": "system prompt"},
        {"role": "user", "content": "old question"},
        {"role": "assistant", "content": "old answer"},
        {"role": "assistant", "tool_calls": [{"function": {"name": "read_file", "arguments": {"path": "a.txt"}}}]},
        {"role": "tool", "tool_name": "read_file", "content": json.dumps({"ok": True, "result": {"content": "x"}})},
        {"role": "user", "content": "current question"},
        {"role": "assistant", "content": "current answer"},
    ]
    compacted, summary, archived = compact_messages(
        messages, goal="current task", prior_event_messages=[
            {"role": "tool", "tool_name": "list_files", "content": json.dumps({"ok": True, "result": {"entries": ["prior.txt"]}})}
        ], previous_summary="stale next_actions: build the whole project now", keep_recent=2
    )
    assert compacted[0]["content"] == "system prompt"
    assert any(m.get("role") == "user" and m.get("content") == "current task" for m in compacted)
    assert "prior.txt" in summary
    assert "stale next_actions" not in summary
    assert "LOCAL_AGENT_CONTEXT_SUMMARY_V3" in summary
    assert archived
    assert compacted[-1]["content"] == "current answer"
    assert not (compacted[-1].get("role") == "tool")


def test_restored_checkpoint_keeps_one_current_base_system_prompt():
    from agent import core

    messages = [
        {"role": "system", "content": "You are LocalAgent, old system prompt"},
        {"role": "system", "content": core.CONTEXT_SUMMARY_MARKER + "\\nold facts"},
        {"role": "system", "content": "You are LocalAgent, another stale copy of the old system prompt"},
        {"role": "system", "content": core.PLAN_CONTEXT_MARKER + "\\nplan facts"},
        {"role": "user", "content": "continue"},
    ]
    refreshed = core._refresh_saved_system_prompt(messages)
    system_messages = [m for m in refreshed if m.get("role") == "system"]
    assert system_messages[0]["content"] == core.SYSTEM_PROMPT
    assert sum(m["content"] == core.SYSTEM_PROMPT for m in system_messages) == 1
    assert any(core.CONTEXT_SUMMARY_MARKER in m["content"] for m in system_messages)
    assert any(core.PLAN_CONTEXT_MARKER in m["content"] for m in system_messages)
    assert len(system_messages) == 3


def test_event_id_is_preserved_when_messages_are_reloaded_from_persistent_records():
    persisted = {"role": "user", "content": "same request", "_event_id": "db-event-123"}
    restored = dict(persisted)
    ensure_event_ids([restored])
    assert restored["_event_id"] == "db-event-123"


def test_context_estimator_measures_large_history_without_fixed_threshold_gate():
    messages = [{"role": "user", "content": "x" * 80000}]
    assert estimate_tokens(messages) > 10000


def test_context_summary_keeps_tool_result_retrieval_id():
    messages = [
        {"role": "system", "content": "system prompt"},
        {"role": "tool", "tool_name": "run_python", "content": json.dumps({
            "ok": False, "result_id": "tr_abc123", "result": {"exit_code": 1, "stderr": "Traceback"}
        })},
        {"role": "user", "content": "continue"},
        {"role": "assistant", "content": "next"},
    ]
    _, summary, _ = compact_messages(messages, goal="fix script", keep_recent=1)
    assert "tr_abc123" in summary


def test_retrieve_tool_result_fragment_honors_requested_length_without_hidden_cap():
    archive = {"tr_demo": "0123456789" * 1000}
    result = retrieve_tool_result_fragment(archive, "tr_demo", start=10, length=99999)
    assert result["ok"] is True
    assert result["start"] == 10
    assert len(result["content"]) == 9990
    assert result["has_more"] is False
    assert result["next_start"] is None
    assert result["total_chars"] == 10000


def test_retrieve_tool_result_fragment_returns_sequential_exact_offsets():
    archive = {"tr_demo": "0123456789" * 1000}
    first = retrieve_tool_result_fragment(archive, "tr_demo", start=0, length=4000)
    second = retrieve_tool_result_fragment(
        archive, "tr_demo", start=first["next_start"], length=4000
    )
    assert first["content"] + second["content"] == archive["tr_demo"][:8000]
    assert first["end"] == second["start"] == 4000
    assert first["next_start"] == 4000
    assert first["has_more"] is True


def test_retrieve_tool_result_fragment_rejects_unknown_id():
    result = retrieve_tool_result_fragment({}, "tr_missing")
    assert result["ok"] is False
    assert "not found" in result["error"]


def test_context_compaction_does_not_promote_assistant_prose_to_instructions():
    messages = [
        {"role": "system", "content": "system prompt"},
        {"role": "assistant", "content": "Remaining work: build every report immediately."},
        {"role": "assistant", "tool_calls": [{"function": {"name": "write_file", "arguments": {"path": "stage1.txt"}}}]},
        {"role": "tool", "tool_name": "write_file", "content": json.dumps({"ok": True, "result": {"path": "stage1.txt", "bytes_written": 10}})},
        {"role": "user", "content": "Do not overwrite the existing source file."},
        {"role": "assistant", "content": "Current answer"},
    ]
    compacted, summary, archived = compact_messages(messages, goal="Prepare project", keep_recent=2)
    assert "Remaining work: build every report immediately" not in summary
    # The tool interaction is still in the retained recent tail, not in the
    # archived-history summary. Verify the path in the actual working context.
    assert any("stage1.txt" in json.dumps(m, ensure_ascii=False) for m in compacted)
    assert any(m.get("role") == "user" and "Do not overwrite the existing source file" in m.get("content", "") for m in compacted)
    assert archived


def test_compaction_rebuilds_from_raw_archive_across_multiple_compactions():
    prior = [
        {"role": "assistant", "content": "Do all remaining stages now."},
        {"role": "tool", "tool_name": "write_file", "content": json.dumps({"ok": True, "result": {"path": "verified.csv"}})},
    ]
    messages = [
        {"role": "system", "content": "system prompt"},
        {"role": "tool", "tool_name": "read_file", "content": json.dumps({"ok": True, "result": {"path": "verified.csv", "content": "sku,qty"}})},
        {"role": "user", "content": "Keep the SKU column unchanged."},
        {"role": "assistant", "content": "Continuing."},
    ]
    compacted, summary, _ = compact_messages(
        messages, goal="Create inventory", prior_event_messages=prior, keep_recent=1
    )
    assert "verified.csv" in summary
    # User instructions are protected verbatim in the working context; they
    # are intentionally not duplicated into the assistant/tool factual summary.
    assert any(
        m.get("role") == "user" and "Keep the SKU column unchanged" in m.get("content", "")
        for m in compacted
    )
    assert "Do all remaining stages now" not in summary


def test_event_deduplication_uses_ids_not_equal_text():
    messages = [
        {"role": "user", "content": "same"},
        {"role": "user", "content": "same"},
    ]
    ensure_event_ids(messages)
    assert messages[0]["_event_id"] != messages[1]["_event_id"]
    duplicate = dict(messages[0])
    compacted, removed = deduplicate_event_ids([*messages, duplicate])
    assert removed == 1
    assert len(compacted) == 2


def test_event_ids_are_not_inferred_from_result_ids_or_payloads():
    messages = [
        {"role": "tool", "tool_name": "terminal", "content": json.dumps({"ok": True, "result_id": "tr_same"})},
        {"role": "tool", "tool_name": "terminal", "content": json.dumps({"ok": True, "result_id": "tr_same"})},
    ]
    ensure_event_ids(messages)
    assert messages[0]["_event_id"] != messages[1]["_event_id"]


def test_event_deduplication_preserves_distinct_identical_messages_and_collapses_system_duplicates():
    messages = [
        {"role": "system", "content": "base system prompt"},
        {"role": "system", "content": "base system prompt"},
        {"role": "user", "content": "same", "_event_id": "user-event-1"},
        {"role": "user", "content": "same", "_event_id": "user-event-2"},
        {"role": "tool", "content": "same result", "_event_id": "tool-operation-1"},
        {"role": "tool", "content": "same result", "_event_id": "tool-operation-1"},
    ]
    compacted, removed = deduplicate_event_ids(messages)
    assert removed == 2
    assert sum(m.get("role") == "system" for m in compacted) == 1
    assert [m["_event_id"] for m in compacted if m.get("role") == "user"] == [
        "user-event-1", "user-event-2"
    ]
    assert sum(m.get("role") == "tool" for m in compacted) == 1


def test_compaction_keeps_original_request_as_user_turn_without_copying_it_into_summary():
    goal = "Найди информацию и сравни варианты"
    messages = [
        {"role": "system", "content": "base"},
        {"role": "user", "content": goal, "_event_id": "goal-event"},
        {"role": "assistant", "content": "intermediate prose"},
        {"role": "tool", "content": "observation", "_event_id": "tool-1"},
        {"role": "assistant", "content": "latest response"},
    ]
    compacted, summary, _ = compact_messages(
        messages, goal=goal, goal_event_id="goal-event", keep_recent=1
    )
    user_turns = [m for m in compacted if m.get("role") == "user"]
    assert len(user_turns) == 1
    assert user_turns[0]["content"] == goal
    assert goal not in summary
    assert "observation" in summary


def test_context_growth_forecast_includes_model_and_expected_output():
    messages = [{"role": "user", "content": "x" * 1000}]
    stats = context_growth_forecast(messages, 10000, expected_output_tokens=2000, model="qwen3.5:9b")
    assert stats["model"] == "qwen3.5:9b"
    assert stats["expected_growth_tokens"] == 2000
    assert stats["projected_tokens"] > stats["estimated_tokens"]
    assert stats["usage_ratio"] < stats["projected_ratio"]


def test_llm_context_compaction_preserves_exact_goal_and_uses_model_summary(monkeypatch):
    from agent import core

    captured = {}
    def fake_chat(messages, tools=None, reasoning=True, model=None, target_client=None):
        captured["messages"] = messages
        return {"message": {"content": "Facts: app.py was created and the tests passed."}}
    monkeypatch.setattr(core, "_client_chat", fake_chat)
    summary = core._compact_context_summary_with_llm(
        "Создай приложение и проверь его.",
        "История: вызов terminal создал app.py; pytest завершился успешно.",
    )
    assert summary.startswith("Compacted working state (LLM compaction):")
    assert "Создай приложение и проверь его." not in summary
    assert "app.py was created" in summary
    assert "Deterministic factual projection" in captured["messages"][1]["content"]


def test_llm_context_compaction_falls_back_when_model_returns_empty(monkeypatch):
    from agent import core
    monkeypatch.setattr(core, "_client_chat", lambda *a, **k: {"message": {"content": ""}})
    assert core._compact_context_summary_with_llm("goal", "facts") is None


def test_direct_file_load_can_use_capacity_above_compaction_threshold(monkeypatch):
    from agent import core
    from agent.core import _guard_loaded_file_context

    monkeypatch.setattr(core, "_model_context_budget", lambda model, checkpoint: (10000, 2048))
    def fake_estimate(messages, model=None):
        if any(message.get("role") == "system" and "function" in str(message.get("content", "")) for message in messages):
            return 7000
        return 100
    monkeypatch.setattr(core, "estimate_tokens", fake_estimate)
    monkeypatch.setattr(core, "_estimate_context_media_tokens", lambda messages: 0)

    result = _guard_loaded_file_context(
        {"ok": True, "kind": "text", "name": "fits.txt", "extracted_text": "x" * 500},
        [{"role": "user", "content": "existing history"}],
        {},
        "test-model",
    )
    assert result["ok"] is True
    assert result["extracted_text"] == "x" * 500


def test_direct_file_load_is_trimmed_to_remaining_context_budget(monkeypatch):
    from agent import core
    from agent.core import _guard_loaded_file_context

    class FakeClient:
        def model_profile(self, model):
            assert model == "qwen3.5:9b"
            return {"runtime_context_limit": 32768, "num_ctx": 32768, "num_predict": 4096, "runtime_context_confirmed": True}

    monkeypatch.setattr(core, "_task_client", lambda: FakeClient())

    result = _guard_loaded_file_context(
        {"ok": True, "kind": "text", "name": "large.txt",
         "extracted_text": "x" * 180000, "start_char": 0, "end_char": 180000,
         "total_chars": 180000, "has_more": False, "next_start": None},
        [],
        {"model_num_ctx": 32768, "model_num_predict": 4096},
        "qwen3.5:9b",
    )
    assert result["ok"] is True
    assert len(result["extracted_text"]) < 180000
    assert result["has_more"] is True
    assert result["next_start"] == result["end_char"]
    assert "automatically shortened" in result["note"]


def test_direct_file_load_fits_when_context_has_room(monkeypatch):
    from agent import core
    from agent.core import _guard_loaded_file_context

    class FakeClient:
        def model_profile(self, model):
            assert model == "qwen3.5:9b"
            return {"runtime_context_limit": 32768, "num_ctx": 32768, "num_predict": 4096, "runtime_context_confirmed": True}

    monkeypatch.setattr(core, "_task_client", lambda: FakeClient())

    result = _guard_loaded_file_context(
        {"ok": True, "kind": "text", "name": "small.txt",
         "extracted_text": "Короткий текст."},
        [],
        {"model_num_ctx": 32768, "model_num_predict": 4096},
        "qwen3.5:9b",
    )
    assert result["ok"] is True


def test_actual_context_overflow_removes_direct_file_payload():
    import json
    from agent.core import _replace_overflowed_file_load_with_error

    messages = [
        {"role": "assistant", "tool_calls": [{"id": "call-1"}]},
        {"role": "tool", "tool_name": "load_file_for_model",
         "content": json.dumps({"ok": True, "result": {"kind": "image"}})},
        {"role": "user", "content": "Attached image", "attachments": [{"kind": "image", "path": "/tmp/a.png"}]},
    ]
    assert _replace_overflowed_file_load_with_error(messages) is True
    assert len(messages) == 2
    payload = json.loads(messages[-1]["content"])
    assert payload["ok"] is False
    assert "context-window overflow" in payload["error"]


def test_context_growth_forecast_adds_observed_input_growth_and_response_reserve():
    from agent.context import context_growth_forecast

    messages = [
        {"role": "user", "content": "x"},
        {"role": "tool", "content": "z" * 9000},
        {"role": "tool", "content": "z" * 9000},
        {"role": "tool", "content": "z" * 9000},
    ]
    stats = context_growth_forecast(messages, 50000, expected_output_tokens=2000, model="qwen3.5:9b")
    assert stats["observed_next_input_tokens"] > 0
    assert stats["response_reserve_tokens"] == 2000
    assert stats["expected_growth_tokens"] == stats["observed_next_input_tokens"] + 2000


def test_cyrillic_context_estimate_is_more_conservative_than_old_three_chars_rule():
    latin = estimate_tokens([{"role": "user", "content": "a" * 9000}])
    cyrillic = estimate_tokens([{"role": "user", "content": "я" * 9000}])
    assert cyrillic > latin
    assert cyrillic >= 5000


def test_context_forecast_reports_script_aware_estimator():
    stats = context_growth_forecast(
        [{"role": "user", "content": "Проверка размера контекста" * 100}],
        32768,
        model="qwen3.5:9b",
    )
    assert stats["estimate_kind"] == "conservative_script_aware_heuristic"


def test_compaction_preserves_newest_requested_tool_results_verbatim():
    from agent.context import compact_messages

    messages = [{"role": "system", "content": "system"}, {"role": "user", "content": "goal"}]
    for index in range(30):
        messages.append({
            "role": "assistant",
            "tool_calls": [{
                "id": f"call-{index}",
                "function": {"name": "read_file", "arguments": {"path": f"file-{index}.txt"}},
            }],
            "_event_id": f"call-event-{index}",
        })
        messages.append({
            "role": "tool",
            "tool_name": "read_file",
            "content": f"FULL-TOOL-RESULT-{index:02d}-" + ("x" * 800),
            "_event_id": f"result-event-{index}",
        })

    compacted, summary, archived = compact_messages(
        messages, goal="goal", keep_recent=0, keep_recent_tool_results=24,
    )
    retained_results = [m for m in compacted if m.get("role") == "tool"]
    assert len(retained_results) == 24
    assert "FULL-TOOL-RESULT-06-" in retained_results[0]["content"]
    assert "FULL-TOOL-RESULT-29-" in retained_results[-1]["content"]
    assert all(
        any(call.get("role") == "assistant" and call.get("_event_id") == f"call-event-{i}"
            for call in compacted)
        for i in range(6, 30)
    )
    assert len([m for m in archived if m.get("role") == "tool"]) == 6
    assert "FULL-TOOL-RESULT-00-" in summary
    assert "FULL-TOOL-RESULT-29-" not in summary


def test_compaction_can_reduce_verbatim_tool_result_retention_to_four():
    from agent.context import compact_messages

    messages = [{"role": "user", "content": "goal"}]
    for index in range(10):
        messages.append({
            "role": "tool", "tool_name": "terminal",
            "content": f"FULL-RESULT-{index:02d}", "_event_id": f"result-{index}",
        })

    compacted, summary, archived = compact_messages(
        messages, goal="goal", keep_recent=0, keep_recent_tool_results=4,
    )
    retained = [m for m in compacted if m.get("role") == "tool"]
    assert [m["content"] for m in retained] == [
        "FULL-RESULT-06", "FULL-RESULT-07", "FULL-RESULT-08", "FULL-RESULT-09",
    ]
    assert len([m for m in archived if m.get("role") == "tool"]) == 6
    assert "FULL-RESULT-00" in summary


def test_compaction_preserves_every_user_message_verbatim():
    messages = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "initial goal"},
        {"role": "assistant", "content": "old response"},
        {"role": "user", "content": "IMPORTANT-CLARIFICATION-" + "x" * 5000},
        {"role": "assistant", "content": "middle response"},
        {"role": "user", "content": "latest clarification"},
        {"role": "assistant", "content": "latest answer"},
    ]
    compacted, summary, archived = compact_messages(messages, goal="initial goal", keep_recent=1)
    users = [m["content"] for m in compacted if m.get("role") == "user"]
    assert users == ["initial goal", "IMPORTANT-CLARIFICATION-" + "x" * 5000, "latest clarification"]
    assert "IMPORTANT-CLARIFICATION-" + "x" * 5000 not in summary
    assert archived


def test_compaction_counts_tool_call_and_result_as_one_recent_interaction():
    call = {"role": "assistant", "tool_calls": [{"id": "c1", "function": {"name": "terminal", "arguments": {"command": "pytest"}}}], "_event_id": "call-1"}
    result = {"role": "tool", "tool_name": "terminal", "content": "pytest: 2 failed", "_event_id": "result-1"}
    messages = [{"role": "system", "content": "system"}, {"role": "user", "content": "goal"},
                {"role": "assistant", "content": "old assistant"}, call, result,
                {"role": "assistant", "content": "latest assistant"}]
    compacted, _, archived = compact_messages(messages, goal="goal", keep_recent=2)
    assert call in compacted and result in compacted
    assert not any(m.get("content") == "old assistant" for m in compacted)
    assert any(m.get("content") == "old assistant" for m in archived)


def test_deduplication_prefers_newest_message_with_same_event_id():
    messages = [{"role": "tool", "tool_name": "terminal", "content": "short receipt", "_event_id": "tool-operation:abc"},
                {"role": "tool", "tool_name": "terminal", "content": "FULL RESTORED OUTPUT", "_event_id": "tool-operation:abc"}]
    compacted, removed = deduplicate_event_ids(messages)
    assert removed == 1
    assert len(compacted) == 1
    assert compacted[0]["content"] == "FULL RESTORED OUTPUT"


def test_context_compaction_does_not_duplicate_structured_stage_prompt():
    import json
    from agent.context import compact_messages
    stage_prompt = "Inspect the package and fix the failing test."
    stage_message = {"role": "user", "content": json.dumps({"stage_instruction": stage_prompt, "stage": "Fix tests"})}
    compacted, _, _ = compact_messages(
        [{"role": "system", "content": "system"}, stage_message,
         {"role": "assistant", "content": "working"}],
        goal=stage_prompt, keep_recent=2,
    )
    user_messages = [m for m in compacted if m.get("role") == "user"]
    assert len(user_messages) == 1
    assert user_messages[0]["content"] == stage_message["content"]


def test_compact_tool_output_preserves_diagnostics_and_bounds_size():
    from agent.context import compact_tool_output
    output = "start\n" + "progress line\n" * 500 + "ERROR: compiler failed at src/main.py:42\n" + "tail\n" * 100
    compacted = compact_tool_output(output, 1200, "compile")
    assert len(compacted) <= 1200
    assert "ERROR: compiler failed at src/main.py:42" in compacted
    assert "the full result is available through get_tool_result" in compacted


def test_full_tool_result_replaces_compact_receipt_in_place():
    import json
    from agent.core import _restore_full_tool_result
    message = {"role": "tool", "tool_name": "terminal", "content": "short output", "_localagent_internal": {"result_id": "tr_restore"}, "_event_id": "tool-operation:abc"}
    archive_entry = {"tool_name": "terminal", "arguments": {"command": "make"}, "content": "FULL OUTPUT WITH ALL ERRORS"}
    retrieval = {"ok": True, "result_id": "tr_restore", "start": 0, "has_more": False, "content": json.dumps(archive_entry)}
    messages = [message]
    assert _restore_full_tool_result(messages, retrieval) is True
    assert len(messages) == 1
    assert messages[0]["content"] == "FULL OUTPUT WITH ALL ERRORS"
    assert messages[0]["_event_id"] == "tool-operation:abc"


def test_event_archive_scopes_history_without_cross_stage_retrieval():
    from agent.context import append_event_archive, latest_archived_messages
    archive = []
    first = [{"role": "tool", "tool_name": "terminal", "content": "stage one", "_event_id": "event-1"}]
    second = [{"role": "tool", "tool_name": "terminal", "content": "stage two", "_event_id": "event-2"}]
    append_event_archive(archive, first, scope_id="stage-one")
    append_event_archive(archive, second, scope_id="stage-two")
    assert [m["content"] for m in latest_archived_messages(archive, scope_id="stage-one")] == ["stage one"]
    assert [m["content"] for m in latest_archived_messages(archive, scope_id="stage-two")] == ["stage two"]
    assert len(archive) == 2


def test_context_builder_reprompts_when_output_exceeds_executor_token_budget():
    from agent.context import estimate_tokens
    from agent.context_builder import build_context_package
    calls = []
    def llm(messages, tools=None):
        calls.append(messages[-1]["content"])
        content = "architecture detail " * 2000 if len(calls) == 1 else "Architecture contract: inspect src/api.py."
        return {"message": {"content": content}}
    package = build_context_package(
        llm, "project knowledge", {"description": "stage", "task_prompt": "inspect"},
        max_chars=100000, token_budget=256,
    )
    assert len(calls) == 2
    assert "exceeded the allocated budget" in calls[1]
    assert estimate_tokens([{"role": "user", "content": package}]) <= 256


def test_dynamic_recent_interaction_cutoff_scales_with_context_budget():
    from agent.context import calculate_recent_interaction_count
    messages = []
    for index in range(20):
        messages.extend([
            {"role": "assistant", "tool_calls": [{"id": f"call-{index}", "function": {"name": "terminal", "arguments": {"command": "echo x"}}}]},
            {"role": "tool", "tool_name": "terminal", "content": "result " * 120},
        ])
    small_count, small_budget = calculate_recent_interaction_count(messages, 8192, 0.8, response_reserve_tokens=1024)
    large_count, large_budget = calculate_recent_interaction_count(messages, 65536, 0.8, response_reserve_tokens=4096)
    assert large_count > small_count
    assert large_budget > small_budget


def test_dynamic_recent_cutoff_accounts_for_multimodal_payload_cost():
    from agent.context import calculate_recent_interaction_count
    text_messages = []
    image_messages = []
    for index in range(10):
        call = {"role": "assistant", "tool_calls": [{"id": f"call-{index}", "function": {"name": "terminal", "arguments": {"command": "echo x"}}}]}
        result = {"role": "tool", "tool_name": "terminal", "content": "result"}
        text_messages.extend([dict(call), dict(result)])
        image_messages.extend([dict(call), dict(result, attachments=[{"kind": "image"}])])
    text_count, _ = calculate_recent_interaction_count(text_messages, 8192, 0.8, response_reserve_tokens=1024)
    image_count, _ = calculate_recent_interaction_count(image_messages, 8192, 0.8, response_reserve_tokens=1024)
    assert image_count < text_count


def test_event_archive_is_append_only_and_condensation_names_replaced_events():
    from agent.context import append_event_archive, append_condensation_event, latest_archived_messages
    messages = [{"role": "tool", "tool_name": "terminal", "content": "short", "_event_id": "tool-event-1"}]
    archive = []
    assert append_event_archive(archive, messages) == 1
    messages[0]["content"] = "full restored output"
    assert append_event_archive(archive, messages) == 1
    assert len(archive) == 2
    assert latest_archived_messages(archive)[0]["content"] == "full restored output"
    event = append_condensation_event(archive, ["tool-event-1"], "summary", len(archive))
    assert event["forgotten_event_ids"] == ["tool-event-1"]
    assert event["summary"] == "summary"
    assert len(archive) == 3


def test_context_discovery_uses_remaining_executor_token_budget():
    from agent.context import estimate_tokens
    from agent.context_discovery import discover_context
    answer = discover_context(
        lambda messages, tools=None: {"message": {"content": "relevant contract detail " * 2000}},
        "project knowledge", "what contract matters?", token_budget=256,
    )
    assert estimate_tokens([{"role": "user", "content": answer}]) <= 256


def test_terminal_output_classes_have_distinct_limits():
    from agent.core import _terminal_output_mode
    assert _terminal_output_mode("pip install requests") == ("install", 1200)
    assert _terminal_output_mode("cmake --build .") == ("compile", 2600)
    assert _terminal_output_mode("pytest -q") == ("tests", 2200)
    assert _terminal_output_mode("cd /tmp && python -m pytest -q") == ("tests", 2200)
    assert _terminal_output_mode('grep "pip install" requirements.txt') == ("file", None)
    assert _terminal_output_mode("web-search local llm agents") == ("web", 1800)
    assert _terminal_output_mode("cat huge.log") == ("file", None)
    assert _terminal_output_mode("custom-command --verbose") == ("unknown", None)


def test_tool_generated_media_is_compacted_with_its_tool_interaction():
    call = {"role": "assistant", "tool_calls": [{"id": "media-call", "function": {"name": "load_file_for_model", "arguments": {"path": "scan.pdf"}}}]}
    result = {"role": "tool", "tool_name": "load_file_for_model", "content": "document extracted"}
    media = {"role": "user", "content": "Media extracted from scan.pdf", "attachments": [{"kind": "image"}], "_event_id": "tool-operation:media-op:media:1"}
    messages = [{"role": "system", "content": "system"}, {"role": "user", "content": "inspect the document"},
                call, result, media, {"role": "assistant", "content": "current progress"}]
    compacted, _, archived = compact_messages(messages, goal="inspect the document", keep_recent=1)
    assert media in archived
    assert call in archived and result in archived
    assert not any(m.get("attachments") for m in compacted)


def test_file_context_guard_drops_optional_visuals_only_when_physical_capacity_requires_it(monkeypatch):
    from agent import core

    monkeypatch.setattr(core, "_model_context_budget", lambda model, checkpoint: (10000, 2048))

    def fake_estimate(messages, model=None):
        content = " ".join(str(message.get("content") or "") for message in messages)
        # Keep the existing history below the physical limit after optional
        # visuals are removed, while making history + visuals exceed it.
        if "short extracted text" in content:
            return 22000 if any(message.get("role") == "system" for message in messages) else 5
        return 5

    monkeypatch.setattr(core, "estimate_tokens", fake_estimate)
    monkeypatch.setattr(core, "_estimate_context_media_tokens", lambda messages: 0)

    result = core._guard_loaded_file_context(
        {"ok": True, "kind": "text", "name": "report.pdf", "extracted_text": "short extracted text",
         "_model_attachments": [{"kind": "image", "path": f"/tmp/page-{i}.png"} for i in range(12)]},
        [{"role": "user", "content": "existing history"}],
        {"model_num_ctx": 32768, "model_num_predict": 4096},
        "qwen3.5:9b",
    )
    assert result["ok"] is True
    assert result["_model_attachments"] == []
    assert "Visual pages" in result["note"]


def test_file_context_budget_can_exceed_old_fixed_32k_limit_when_window_allows(monkeypatch):
    from agent import core
    from agent.core import _guard_loaded_file_context

    class FakeClient:
        def model_profile(self, model):
            assert model == "qwen3.5:9b"
            return {"runtime_context_limit": 100000, "num_ctx": 100000, "num_predict": 4096, "runtime_context_confirmed": True}

    monkeypatch.setattr(core, "_task_client", lambda: FakeClient())
    result = _guard_loaded_file_context(
        {"ok": True, "kind": "text", "name": "large-but-fitting.txt", "extracted_text": "x" * 150000},
        [],
        # The checkpoint still carries the old 32k snapshot; the live
        # inference profile is authoritative and exposes the larger window.
        {"model_num_ctx": 32768, "model_num_predict": 4096},
        "qwen3.5:9b",
    )
    assert result["ok"] is True


def test_get_tool_result_uses_remaining_token_budget():
    import json
    from agent import core
    archive = {"large-result": "x" * 100000}
    messages = [{"role": "user", "content": "current task"}]
    context_limit = 32768
    reserve = 4096
    result = core._run_internal_tool(
        "get_tool_result", {"result_id": "large-result", "start": 0, "length": 100000}, archive,
        context_messages=messages, context_limit=context_limit, model=None,
        response_reserve_tokens=reserve,
    )
    assert result["ok"] is True
    assert result["has_more"] is True
    assert len(result["content"]) < len(archive["large-result"])
    available = core._remaining_context_token_budget(
        messages, context_limit, None,
        response_reserve_tokens=reserve,
    )
    returned_tokens = core.estimate_tokens([{"role": "tool", "content": json.dumps(result, ensure_ascii=False)}])
    assert returned_tokens <= available


def test_terminal_output_fit_respects_remaining_context_tokens():
    from agent import core
    messages = [{"role": "user", "content": "current task"}]
    context_limit = 32768
    reserve = 4096
    payload = {"exit_code": 1, "_terminal_command": "cat build.log", "state": "exited"}
    full_output = "normal build output line\n" * 10000 + "ERROR: final failure detail\n"
    available = core._remaining_context_token_budget(messages, context_limit, None, response_reserve_tokens=reserve)
    clipped, truncated = core._fit_terminal_output_to_context(
        full_output, 100000, "file", payload, "result-123", messages,
        context_limit, None, reserve,
    )
    receipt_state = dict(payload, _terminal_text=clipped, output_truncated=truncated)
    receipt = core._terminal_receipt_text(receipt_state, "result-123")
    assert truncated is True
    assert "ERROR: final failure detail" in clipped
    assert core.estimate_tokens([{"role": "tool", "content": receipt}]) - 32 <= available



def test_compaction_keeps_facts_beyond_old_160_event_limit_and_soft_char_budget():
    from agent.context import compact_messages

    messages = [{"role": "system", "content": "system"}, {"role": "user", "content": "goal"}]
    for index in range(220):
        messages.append({
            "role": "tool",
            "tool_name": "terminal",
            "content": f"RESULT-FACT-{index:03d}",
            "_event_id": f"event-{index:03d}",
        })

    compacted, summary, archived = compact_messages(
        messages, goal="goal", keep_recent=0, max_summary_chars=256,
    )

    assert len(archived) == 220
    assert "RESULT-FACT-000" in summary
    assert "RESULT-FACT-159" in summary
    assert "RESULT-FACT-160" in summary
    assert "RESULT-FACT-219" in summary
    assert len(summary) > 256  # the limit is soft; facts are not silently discarded
    assert not any(m.get("role") == "tool" for m in compacted)


def test_compaction_does_not_drop_early_facts_when_summary_exceeds_character_budget():
    from agent.context import compact_messages

    messages = [
        {"role": "user", "content": "goal"},
        {"role": "tool", "tool_name": "terminal", "content": "EARLY-CRITICAL-FACT-" + "A" * 800, "_event_id": "early"},
        {"role": "tool", "tool_name": "terminal", "content": "LATEST-FACT-" + "B" * 800, "_event_id": "latest"},
    ]
    _, summary, archived = compact_messages(
        messages, goal="goal", keep_recent=0, max_summary_chars=300,
    )

    assert len(archived) == 2
    assert "EARLY-CRITICAL-FACT-" in summary
    assert "LATEST-FACT-" in summary




def test_llm_context_compaction_receives_full_factual_projection_without_50k_truncation(monkeypatch):
    from agent import core

    captured = {}
    def fake_chat(messages, tools=None, reasoning=True, model=None, target_client=None):
        captured["content"] = messages[-1]["content"]
        return {"message": {"content": "summary"}}

    monkeypatch.setattr(core, "_client_chat", fake_chat)
    facts = "FACT-" + ("x" * 51000)
    assert core._compact_context_summary_with_llm("goal", facts) == "Compacted working state (LLM compaction):\nsummary"
    assert facts in captured["content"]


def test_sequential_compactions_keep_old_archive_facts_available_to_projection():
    from agent.context import append_event_archive, latest_archived_messages, compact_messages

    archive = []
    first_batch = [
        {"role": "tool", "tool_name": "terminal", "content": "FIRST-COMPACTION-FACT", "_event_id": "first"}
    ]
    append_event_archive(archive, first_batch, scope_id="stage")
    second_batch = [
        {"role": "tool", "tool_name": "terminal", "content": "SECOND-COMPACTION-FACT", "_event_id": "second"}
    ]
    append_event_archive(archive, second_batch, scope_id="stage")

    _, summary, archived = compact_messages(
        [{"role": "user", "content": "goal"}],
        goal="goal",
        keep_recent=0,
        prior_event_messages=latest_archived_messages(archive, scope_id="stage"),
    )

    assert len(archived) == 0
    assert "FIRST-COMPACTION-FACT" in summary
    assert "SECOND-COMPACTION-FACT" in summary



def test_model_context_budget_queries_live_profile_for_pinned_primary_model(monkeypatch):
    from agent import core

    class FakeClient:
        def model_profile(self, model):
            assert model == "primary-model"
            return {
                "runtime_context_limit": 65536,
                "num_ctx": 65536,
                "num_predict": 4096,
                "runtime_context_confirmed": True,
            }

    monkeypatch.setattr(core, "_task_client", lambda: FakeClient())
    assert core._model_context_budget(
        "primary-model",
        {
            "provider": "ollama",
            "model": "primary-model",
            "model_num_ctx": 32768,
            "model_num_predict": 2048,
        },
    ) == (65536, 4096)


def test_model_context_budget_resolves_distinct_executor_model(monkeypatch):
    from agent import core

    class FakeClient:
        def model_profile(self, model):
            assert model == "executor-model"
            return {
                "num_ctx": 65536,
                "runtime_context_limit": 49152,
                "num_predict": 3072,
            }

    monkeypatch.setattr(core, "_task_client", lambda: FakeClient())
    assert core._model_context_budget(
        "executor-model",
        {
            "provider": "ollama",
            "model": "primary-model",
            "model_num_ctx": 32768,
            "model_num_predict": 4096,
        },
    ) == (49152, 3072)


def test_model_context_budget_uses_live_llama_cpp_profile_not_config_or_checkpoint(monkeypatch):
    from agent import core

    class FakeClient:
        def model_profile(self, model):
            assert model == "executor-model"
            return {
                "num_ctx": 65536,
                "runtime_context_limit": 65536,
                "num_predict": None,
                "source": "llama_cpp_router_args",
                "runtime_context_confirmed": True,
            }

    from dataclasses import replace
    monkeypatch.setattr(core, "settings", replace(core.settings, llama_cpp_context=32768))
    monkeypatch.setattr(core, "_task_client", lambda: FakeClient())
    assert core._model_context_budget(
        "executor-model",
        {"provider": "llama_cpp", "model": "primary-model", "model_num_ctx": 32768},
    ) == (65536, 2048)


def test_model_context_budget_does_not_trust_stale_checkpoint_when_profile_unavailable(monkeypatch):
    from agent import core

    class FakeClient:
        def model_profile(self, model):
            raise RuntimeError("server unavailable")

    monkeypatch.setattr(core, "_task_client", lambda: FakeClient())
    assert core._model_context_budget(
        "primary-model",
        {"provider": "llama_cpp", "model": "primary-model", "model_num_ctx": 65536},
    ) == (4096, 2048)


def test_context_builder_fails_after_all_budget_reduction_attempts():
    import pytest
    from agent.context_builder import MAX_REDUCTION_ATTEMPTS, build_context_package

    calls = []

    def llm(messages, tools=None):
        calls.append(messages[-1]["content"])
        return {"message": {"content": "too large " * 2000}}

    with pytest.raises(ValueError, match="exceeded its 128-token budget"):
        build_context_package(
            llm,
            "project knowledge",
            {"description": "stage", "task_prompt": "inspect"},
            token_budget=128,
        )

    assert len(calls) == MAX_REDUCTION_ATTEMPTS
    assert all("Rewrite it shorter" in call for call in calls[1:])







def test_large_factual_projection_is_compacted_in_bounded_chunks(monkeypatch):
    import re
    from agent import core

    calls = []

    def fake_chat(messages, tools=None, reasoning=True, model=None):
        prompt = messages[-1]["content"]
        calls.append(core.estimate_tokens(messages, model=model))
        ids = re.findall(r"tr_[a-f0-9]{16}", prompt)
        codes = re.findall(r'"exit_code":\s*(-?\d+)', prompt)
        compacted = [
            f"terminal result {result_id} exit_code: {code} state: exited"
            for result_id, code in zip(ids, codes)
        ]
        return {"message": {"content": "\n".join(compacted)}}

    monkeypatch.setattr(core, "_client_chat", fake_chat)
    facts = "[LOCAL_AGENT_CONTEXT_SUMMARY_V3]\nheader\n" + "\n".join(
        f'Tool result terminal [result_id=tr_{index:016x}]: {{"exit_code": {index % 2}, "state": "exited"}}'
        for index in range(24)
    )

    result = core._compact_context_summary_with_llm(
        "goal",
        facts,
        model="small-test-model",
        input_budget_tokens=1024,
    )

    assert result is not None
    assert len(calls) > 1
    assert max(calls) <= 1024
    for index in range(24):
        assert f"tr_{index:016x}" in result
        assert f"exit_code: {index % 2}" in result


def test_chunk_compaction_accepts_summary_without_semantic_acceptance(monkeypatch):
    from agent import core

    calls = []

    def fake_chat(messages, tools=None, reasoning=True, model=None):
        calls.append(messages[-1]["content"])
        return {"message": {"content": "The operations completed successfully."}}

    monkeypatch.setattr(core, "_client_chat", fake_chat)
    facts = "[LOCAL_AGENT_CONTEXT_SUMMARY_V3]\nheader\n" + "\n".join(
        f'Tool result terminal [result_id=tr_{index:016x}]: {{"exit_code": 1, "state": "exited"}}'
        for index in range(20)
    )

    result = core._compact_context_summary_with_llm(
        "goal",
        facts,
        model="small-test-model",
        input_budget_tokens=1024,
    )

    assert len(calls) > 1
    assert "The operations completed successfully." in result
    assert "tr_0000000000000000" not in result



def test_event_archive_validation_accepts_valid_versions_and_condensation():
    import pytest
    from agent.context import append_event_archive, append_condensation_event, validate_event_archive

    archive = []
    first = [{"role": "tool", "tool_name": "terminal", "content": "first", "_event_id": "event-1"}]
    append_event_archive(archive, first, scope_id="stage-a")
    append_condensation_event(archive, ["event-1"], "summary", len(archive), scope_id="stage-a")
    assert validate_event_archive(archive) is True


def test_event_archive_validation_rejects_tampered_message():
    import pytest
    from agent.context import append_event_archive, validate_event_archive

    archive = []
    append_event_archive(
        archive,
        [{"role": "tool", "tool_name": "terminal", "content": "original", "_event_id": "event-1"}],
        scope_id="stage-a",
    )
    archive[0]["message"]["content"] = "tampered"
    with pytest.raises(ValueError, match="Нарушена целостность"):
        validate_event_archive(archive)


def test_event_archive_validation_rejects_duplicate_archive_ids():
    import pytest
    from agent.context import append_event_archive, validate_event_archive

    archive = []
    append_event_archive(
        archive,
        [{"role": "tool", "tool_name": "terminal", "content": "one", "_event_id": "event-1"}],
    )
    duplicate = dict(archive[0])
    archive.append(duplicate)
    with pytest.raises(ValueError, match="Дублируется archive_id"):
        validate_event_archive(archive)


def test_event_archive_validation_rejects_dangling_or_cross_scope_condensation_refs():
    import pytest
    from agent.context import append_event_archive, append_condensation_event, validate_event_archive

    archive = []
    append_event_archive(
        archive,
        [{"role": "tool", "tool_name": "terminal", "content": "stage one", "_event_id": "event-1"}],
        scope_id="stage-a",
    )
    append_condensation_event(archive, ["event-1"], "valid summary", len(archive), scope_id="stage-b")
    with pytest.raises(ValueError, match="отсутствующее, чужое или будущее"):
        validate_event_archive(archive)


def test_event_archive_validation_rejects_future_condensation_reference():
    import pytest
    from agent.context import append_event_archive, append_condensation_event, validate_event_archive

    archive = []
    append_condensation_event(archive, ["event-later"], "summary", 0, scope_id="stage-a")
    append_event_archive(
        archive,
        [{"role": "tool", "tool_name": "terminal", "content": "later", "_event_id": "event-later"}],
        scope_id="stage-a",
    )
    with pytest.raises(ValueError, match="отсутствующее, чужое или будущее"):
        validate_event_archive(archive)



def test_event_archive_validation_allows_later_versions_of_a_referenced_event():
    from agent.context import append_event_archive, append_condensation_event, validate_event_archive

    archive = []
    first = [{"role": "tool", "tool_name": "terminal", "content": "short", "_event_id": "event-1"}]
    append_event_archive(archive, first, scope_id="stage-a")
    append_condensation_event(archive, ["event-1"], "summary", len(archive), scope_id="stage-a")
    revised = [{"role": "tool", "tool_name": "terminal", "content": "full restored output", "_event_id": "event-1"}]
    append_event_archive(archive, revised, scope_id="stage-a")
    assert validate_event_archive(archive) is True



def test_tool_result_archives_require_matching_complete_copies():
    import json
    import pytest
    from agent.core import _validate_tool_result_archives

    result_id = "tr_0123456789abcdef"
    safe = {
        result_id: json.dumps({
            "tool_name": "terminal",
            "arguments": {"command": "echo ok"},
            "content": "ok",
        })
    }
    raw = {result_id: '{"ok":true,"result":"ok"}'}
    assert _validate_tool_result_archives(safe, raw) is True

    with pytest.raises(ValueError, match="Нарушена целостность архивов"):
        _validate_tool_result_archives(safe, {})


def test_tool_result_archives_reject_malformed_or_partial_receipts():
    import pytest
    from agent.core import _validate_tool_result_archives

    result_id = "tr_0123456789abcdef"
    with pytest.raises(ValueError, match="Повреждён JSON"):
        _validate_tool_result_archives({result_id: "not-json"}, {result_id: "raw"})
    with pytest.raises(ValueError, match="Неполная архивная квитанция"):
        _validate_tool_result_archives(
            {result_id: '{"tool_name":"terminal","content":"missing arguments"}'},
            {result_id: "raw"},
        )
    with pytest.raises(ValueError, match="Некорректный result_id"):
        _validate_tool_result_archives(
            {"result-1": '{"tool_name":"terminal","arguments":{},"content":"ok"}'},
            {"result-1": "raw"},
        )



def test_tool_result_archives_reject_dangling_receipt_references():
    import json
    import pytest
    from agent.core import _validate_tool_result_archives

    with pytest.raises(ValueError, match="отсутствующие результаты"):
        _validate_tool_result_archives(
            {}, {},
            [{
                "role": "tool",
                "tool_name": "terminal",
                "content": "output\n[result_id=tr_0123456789abcdef]",
            }],
        )



def test_event_archive_condensation_cannot_reference_message_archive_id():
    import pytest
    from agent.context import append_event_archive, append_condensation_event, validate_event_archive

    archive = []
    append_event_archive(
        archive,
        [{"role": "tool", "tool_name": "terminal", "content": "result", "_event_id": "event-1"}],
        scope_id="stage-a",
    )
    message_archive_id = archive[0]["archive_id"]
    append_condensation_event(
        archive, [message_archive_id], "summary", len(archive), scope_id="stage-a"
    )
    with pytest.raises(ValueError, match="отсутствующее, чужое или будущее"):
        validate_event_archive(archive)

def test_internal_llm_prompts_enforce_english_language_policy():
    from agent import core
    from agent import context_builder

    assert "All internal agent-to-LLM communication MUST be in English" in core.SYSTEM_PROMPT
    assert "state summary in English" in core.CONTEXT_COMPACTION_SYSTEM_PROMPT
    assert "All generated plan content must be in English" in core.PLAN_SYSTEM_PROMPT
    assert "task_prompt in English" in core.STEP_TASK_PROMPT_SYSTEM
    assert "All decisions and reasons must be in English" in core.STAGE_REVIEWER_SYSTEM_PROMPT
    assert "The Planner handles follow-ups for revise_stage, revise_plan, and blocked." in core.STAGE_REVIEWER_SYSTEM_PROMPT
    import inspect
    assert "final stage report must be in English" in inspect.getsource(core._build_executor_stage_messages)
    assert "Write in English" in context_builder.SYSTEM_PROMPT
    assert "diagnostic reasoning and free-text responses must be in English" in core.TERMINAL_DIAGNOSTIC_SYSTEM_PROMPT



def test_message_summary_uses_english_labels_and_preserves_original_source_text():
    from agent.context import _message_summary

    original_text = "Проверь файл /workspace/Проект/Исходные данные/отчёт.xlsx"
    user_rows = _message_summary({
        "role": "user",
        "content": original_text,
        "attachments": [{
            "name": "отчёт.xlsx",
            "kind": "document",
            "path": "/workspace/Проект/Исходные данные/отчёт.xlsx",
        }],
    })
    joined_user = "\n".join(user_rows)
    assert "User message" in joined_user
    assert original_text in joined_user
    assert "/workspace/Проект/Исходные данные/отчёт.xlsx" in joined_user
    assert "Проверь файл" in joined_user
    assert not any(label in joined_user for label in ("Сообщение пользователя", "Вложения пользовательского сообщения"))

    tool_rows = _message_summary({
        "role": "tool",
        "tool_name": "terminal",
        "content": json.dumps({"result": {"stdout": "Сборка завершена", "path": "/workspace/Проект/Исходные данные/отчёт.xlsx"}}, ensure_ascii=False),
    })
    joined_tool = "\n".join(tool_rows)
    assert "Tool result terminal" in joined_tool
    assert "Сборка завершена" in joined_tool
    assert "/workspace/Проект/Исходные данные/отчёт.xlsx" in joined_tool




def test_attachment_extraction_uses_english_wrappers_and_preserves_source_names():
    import io
    import pytest
    openpyxl = pytest.importorskip("openpyxl")
    from agent.attachments import _extract_document, model_message_content

    workbook = openpyxl.Workbook()
    sheet = workbook.active
    sheet.title = "Отчёт 2026"
    sheet["A1"] = "Исходные данные"
    output = io.BytesIO()
    workbook.save(output)
    workbook.close()

    extracted = _extract_document(
        "отчёт.xlsx",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        output.getvalue(),
        max_chars=20000,
    )
    assert "[Sheet: Отчёт 2026;" in extracted
    assert "[The first 12 rows of this sheet are shown;" in extracted
    assert "Исходные данные" in extracted
    assert "[Лист:" not in extracted

    path = "/workspace/Проект/Исходные данные/отчёт.xlsx"
    content = model_message_content(
        "Проверь приложенный документ",
        [{
            "kind": "document",
            "name": "отчёт.xlsx",
            "host_workspace_path": path,
            "extracted_text": extracted,
        }],
    )
    assert "Attached document: отчёт.xlsx" in content
    assert path in content
    assert "Исходные данные" in content
    assert "Original file saved in the container" in content


def test_assembled_compacted_context_uses_english_generated_wrappers():
    from agent.context import compact_messages

    path = "/workspace/Проект/Исходные данные/отчёт.xlsx"
    tool_output = json.dumps(
        {"result": {"stdout": "Сборка завершена", "path": path}},
        ensure_ascii=False,
    )
    compacted, summary, _ = compact_messages(
        [
            {"role": "system", "content": "System prompt"},
            {"role": "user", "content": "Continue the task"},
        ],
        goal="Continue the task",
        prior_event_messages=[
            {
                "role": "assistant",
                "tool_calls": [{"function": {"name": "terminal", "arguments": {"command": "pytest"}}}],
            },
            {"role": "tool", "tool_name": "terminal", "content": tool_output},
        ],
        keep_recent=0,
    )
    assert "complete deterministic factual projection" in summary
    assert "Tool call:" in summary
    assert "Tool result terminal:" in summary
    assert "Вызов инструмента:" not in summary
    assert "Результат terminal:" not in summary
    assert path in summary
    assert "Сборка завершена" in summary
    summary_messages = [m for m in compacted if m.get("role") == "system" and "[LOCAL_AGENT_CONTEXT_SUMMARY]" in m.get("content", "")]
    assert len(summary_messages) == 1
    assert path in summary_messages[0]["content"]



def test_get_tool_result_uses_physical_context_capacity_above_compaction_threshold(monkeypatch):
    from agent import core

    def fake_estimate(messages, model=None):
        # The current conversation plus tool schemas already exceeds 80%, but
        # remains below the hard limit after generation and envelope reserves.
        return 8200 if messages[-1].get("role") == "system" else 100

    monkeypatch.setattr(core, "estimate_tokens", fake_estimate)
    monkeypatch.setattr(core, "_estimate_context_media_tokens", lambda messages: 0)

    result_id = "tr_0123456789abcdef"
    result = core._run_internal_tool(
        "get_tool_result",
        {"result_id": result_id, "start": 0, "length": 200},
        {result_id: "x" * 200},
        context_messages=[{"role": "user", "content": "history"}],
        context_limit=10000,
        model="test-model",
        response_reserve_tokens=512,
    )

    assert result["ok"] is True
    assert result["content"] == "x" * 200


def test_get_tool_result_returns_compaction_retry_error_when_physical_capacity_is_exhausted(monkeypatch):
    from agent import core

    monkeypatch.setattr(core, "estimate_tokens", lambda messages, model=None: 9500)
    monkeypatch.setattr(core, "_estimate_context_media_tokens", lambda messages: 0)

    result_id = "tr_0123456789abcdef"
    result = core._run_internal_tool(
        "get_tool_result",
        {"result_id": result_id, "start": 0, "length": 200},
        {result_id: "x" * 200},
        context_messages=[{"role": "user", "content": "history"}],
        context_limit=10000,
        model="test-model",
        response_reserve_tokens=512,
    )

    assert result["ok"] is False
    assert "compacted before retrying" in result["error"]



def test_context_compaction_can_be_forced_after_physical_capacity_error():
    from agent.core import _context_compaction_required

    stats = {"usage_ratio": 0.72, "projected_ratio": 0.91}
    assert _context_compaction_required(stats, 0.95) is False
    assert _context_compaction_required(stats, 0.95, force=True) is True



def test_ask_model_uses_physical_context_capacity_above_compaction_threshold(monkeypatch):
    from agent import core

    captured = {}
    monkeypatch.setattr(core, "estimate_tokens", lambda messages, model=None: (
        10 if len(messages) == 1 and messages[0].get("role") == "user" else 8500
    ))
    monkeypatch.setattr(core, "_task_client", lambda: object())
    monkeypatch.setattr(core, "llama_cpp_aux_client", object())

    def fake_chat(messages, tools=None, reasoning=True, model=None, target_client=None):
        captured["called"] = True
        return {"message": {"content": "A valid auxiliary answer."}}

    monkeypatch.setattr(core, "_client_chat", fake_chat)

    result = core._ask_model_tool(
        {"prompt": "Explain this short question."},
        conversation_id="conversation-1",
        context_messages=[{"role": "user", "content": "existing history"}],
        main_model="main-model",
        context_limit=10000,
        response_reserve_tokens=512,
    )

    assert captured["called"] is True
    assert result["ok"] is True
    assert result["answer"] == "A valid auxiliary answer."
    assert result["_model_visible_limit_chars"] >= 256



def test_ask_model_refreshes_llama_cpp_executor_context_from_server(monkeypatch):
    from agent import core
    from agent.llama_cpp import LlamaCppClient

    captured = {}
    monkeypatch.setattr(core, "estimate_tokens", lambda messages, model=None: (
        10 if len(messages) == 1 and messages[0].get("role") == "user" else 8500
    ))
    main_client = object.__new__(LlamaCppClient)
    monkeypatch.setattr(main_client, "model_profile", lambda model=None: {
        "model": model,
        "runtime_context_limit": 10000,
        "runtime_context_confirmed": True,
        "source": "llama_cpp_runtime_props",
    })
    monkeypatch.setattr(core, "_task_client", lambda: main_client)
    monkeypatch.setattr(core, "llama_cpp_aux_client", object())

    def fake_chat(messages, tools=None, reasoning=True, model=None, target_client=None):
        captured["called"] = True
        return {"message": {"content": "Answer based on the isolated request."}}

    monkeypatch.setattr(core, "_client_chat", fake_chat)

    result = core._ask_model_tool(
        {"prompt": "Answer this short question."},
        conversation_id="conversation-live-context",
        context_messages=[{"role": "user", "content": "existing history"}],
        main_model="executor-model",
        context_limit=4096,  # Deliberately stale caller snapshot.
        response_reserve_tokens=512,
    )

    assert captured["called"] is True
    assert result["ok"] is True
    assert result["_model_visible_limit_chars"] == 714


def test_ask_model_does_not_use_unconfirmed_llama_cpp_context(monkeypatch):
    from agent import core
    from agent.llama_cpp import LlamaCppClient

    main_client = object.__new__(LlamaCppClient)
    monkeypatch.setattr(main_client, "model_profile", lambda model=None: {
        "model": model,
        "runtime_context_limit": 65536,
        "runtime_context_confirmed": False,
        "source": "llama_cpp_config_fallback_unconfirmed",
    })
    monkeypatch.setattr(core, "_task_client", lambda: main_client)
    monkeypatch.setattr(core, "llama_cpp_aux_client", object())
    monkeypatch.setattr(
        core, "_client_chat",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("auxiliary model must not be called")),
    )

    result = core._ask_model_tool(
        {"prompt": "Answer this short question."},
        conversation_id="conversation-unconfirmed-context",
        context_messages=[],
        main_model="executor-model",
        context_limit=65536,
        response_reserve_tokens=2048,
    )

    assert result["ok"] is False
    assert "llama.cpp server did not provide a confirmed runtime context limit" in result["error"]
    assert "Do not shorten the conversation" in result["error"]

def test_stage_report_is_archived_before_compaction_can_reference_it():
    from agent.context import (
        append_event_archive,
        append_condensation_event,
        validate_event_archive,
    )

    archive = []
    scope_id = "stage-review-scope"
    messages = [
        {
            "role": "tool",
            "tool_name": "terminal",
            "content": "Investigation completed.",
            "_event_id": "tool-event-1",
        }
    ]
    append_event_archive(archive, messages, scope_id=scope_id)

    # This mirrors the context-compaction handoff: the report is appended
    # after the initial archive pass, but before compact_messages() archives it.
    report = {
        "role": "assistant",
        "content": "Stage progress report",
        "_event_id": "stage-report-event",
    }
    messages.append(report)
    append_event_archive(archive, [report], scope_id=scope_id)

    forgotten_ids = [message["_event_id"] for message in messages]
    append_condensation_event(
        archive, forgotten_ids, "Compacted stage context", len(archive),
        scope_id=scope_id,
    )

    assert validate_event_archive(archive) is True
    assert any(
        item.get("type") == "message"
        and item.get("event_id") == "stage-report-event"
        and item.get("scope_id") == scope_id
        for item in archive
    )


def test_estimate_tokens_ignores_multimodal_payload_and_counts_text_parts():
    from agent.context import estimate_tokens

    text_only = [{"role": "user", "content": [{"type": "text", "text": "Describe this image"}]}]
    with_payload = [{"role": "user", "content": [
        {"type": "text", "text": "Describe this image"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + ("A" * 200000)}},
    ]}]
    assert estimate_tokens(with_payload) == estimate_tokens(text_only)


def test_context_growth_forecast_prefers_provider_exact_counter():
    from agent.context import context_growth_forecast

    messages = [{"role": "user", "content": "a prompt"}]
    stats = context_growth_forecast(
        messages, 10000, model="local-model",
        exact_counter=lambda supplied: 321,
    )
    assert stats["estimated_tokens"] == 321
    assert stats["estimate_kind"] == "provider_exact"


def test_context_growth_forecast_falls_back_when_provider_counter_unavailable():
    from agent.context import context_growth_forecast

    messages = [{"role": "user", "content": "a prompt"}]
    stats = context_growth_forecast(
        messages, 10000, model="local-model",
        exact_counter=lambda supplied: None,
    )
    assert stats["estimated_tokens"] > 0
    assert stats["estimate_kind"] == "conservative_script_aware_heuristic"
