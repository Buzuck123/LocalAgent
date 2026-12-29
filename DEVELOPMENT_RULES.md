# Development rules

These rules are binding for future LocalAgent development.

## No compatibility with obsolete task/checkpoint formats

- The current task and checkpoint schema is the only supported runtime format.
- Do not add fallback parsing, migrations, aliases, dual readers/writers, or recovery branches for obsolete task/checkpoint shapes.
- When changing a task/checkpoint structure, update its producer, consumer, persistence, and tests together. Keep one canonical representation.
- Do not preserve old task transcripts, tool receipts, stage histories, or checkpoints for compatibility. The user explicitly does not intend to resume old tasks/checkpoints.
- Database schema migrations are a separate concern: retain them only where required for current durable application data, not to revive obsolete task execution state.

## Context management

- Never choose the amount of uncompressed history by a fixed number of messages or tool calls. Calculate it from the active model's context limit, compaction threshold, response reserve, and measured token cost of complete logical interactions.
- A tool call, its result(s), and tool-generated media form one indivisible interaction for compaction.
- Keep the task event archive append-only across stage transitions. Every source event has a stable event ID and an Executor-context scope; storing a revised representation appends a new version instead of overwriting the old one. Context compaction may only read events from its own scope, so a new/revised stage cannot inherit prior-stage observations.
- Every condensation must be an explicit event containing the IDs of all source events and earlier condensation events it supersedes, the summary, and its insertion offset. Never silently delete source events.
- Full tool output remains retrievable. Restoring a complete result replaces the compact receipt for the same source event; it does not create a second logical interaction.
- Summarization is a separate model role, selectable independently from Planner and Executor and pinned per task. The deterministic factual projection remains the fallback if the selected summarization model fails or produces a larger result.
- Context Builder has a strict 20% Executor-context budget. If its result exceeds the budget, ask the Builder to rewrite it shorter and retry; do not silently truncate an oversized package.

## Change discipline

- Do not introduce compatibility code "just in case". Ask before adding any migration or dual-format support.
- Add regression tests for the new canonical behavior and remove tests that only assert obsolete compatibility.
- Do not change unrelated context-budget policies or context-source selection unless the task explicitly asks for it.
