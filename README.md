# LocalAgent

### Version 0.9.0-exp-planner-executor

Версия: 0.9.0-exp-planner-executor

LocalAgent is a local AI agent with switchable Ollama and llama.cpp providers, a persistent conversation planner, and a conversation-scoped Linux execution environment. Project development rules are defined in [DEVELOPMENT_RULES.md](DEVELOPMENT_RULES.md); the current task/checkpoint format is the only supported format.

## Planner–Executor experiment (0.9.0-exp-planner-executor)

When Plan mode is selected, the experimental branch uses three model roles:

- **Planner:** `bonsai2.5-27b` creates self-contained stages and owns the full user goal, current plan, accepted stage results, and review decisions.
- **Executor:** `qwen3.5:9b` receives only the current stage specification and its inputs. Each new or revised stage starts with a fresh Executor context; a `continue_step` keeps the same stage context and replaces the previous Planner clarification in the single stage-instruction message.
- **Summarizer:** independently selected model compresses history when needed. It has no authority over task execution and its output is used only when it is smaller than the deterministic factual projection.
- After each Executor report, Planner may accept the result, continue the same stage, revise the stage, revise the remaining plan, or ask the user for input. Verification suggestions (file presence/non-empty checks, syntax/build/tests, and table/database structure) are advisory guidance for Planner, not controller acceptance gates.
- Three unsuccessful continuations prompt a stage revision. After three stage revisions, the route is replanned. After three unsuccessful plan revisions, the task pauses with a concrete blocker report.
- Each task's project files belong under `/host-workspace/work/<task-id>/`. LocalAgent creates Git checkpoints there; choosing `revise_step` restores that task's last pre-stage checkpoint. Git rollback is confined to that exact task directory.
- Direct Mode keeps its existing model and conversation flow.

The interface provides independent Planner, Executor, and history-summarization model selectors for the active LLM provider. Choices are persisted separately per provider and pinned into each new task checkpoint, so changing the selectors does not alter running or paused tasks. The existing Direct model selector remains dedicated to Direct Mode. Task-category routing (programming, images, video, audio, spreadsheets/databases, writing, etc.) remains future work.

## What's new in 0.7.1

- Bash commands are syntax-checked with `bash -n` before dispatch, preventing unterminated quotes/heredocs from wedging the persistent interactive shell.
- SWE-ReX timeouts trigger a bounded reset and health probe of the conversation's `main` Bash session without recreating the Podman container or deleting files.
- Timeout results report whether shell recovery succeeded; a failed recovery marks the sandbox as unhealthy instead of pretending it is ready.
- Ollama tool-call arguments are normalized strictly and malformed argument payloads become recoverable tool errors instead of crashing the task/checkpoint loop.
- The model sees one terminal tool. LocalAgent waits internally for the command instead of asking the model to poll repeatedly. A silent command is not treated as hung just because it has produced no output; after the configured wait checkpoint, a separate diagnostic agent reviews the command, relevant tool history, prior errors, runtime health, and bounded host/container diagnostics. It can continue waiting or use controlled recovery actions. The command hard timeout is unlimited unless explicitly supplied.
- Cancel closes the active Ollama stream and independently interrupts the remote terminal process; unconfirmed remote cancellation is reported as interrupted, not cancelled.
- The shared Xray proxy is started/reconnected to the configured network and its DNS, SOCKS5 handshake and Privoxy egress are probed from the sandbox before network-dependent terminal commands; recognized mid-command proxy/DNS failures trigger a bounded health recheck but never an automatic command replay.
- The active Ollama model selects Direct vs Plan for new tasks, with a conservative fallback if its response is invalid or unavailable.
- Context maintenance deduplicates stable event IDs at every safe loop boundary (the newest representation wins), records a growth forecast around 60%, and compacts around 80% (configurable from 50% to 95%). The uncompressed recent tail is selected dynamically from the Executor context limit, compaction threshold, response reserve, and measured token cost of complete logical interactions; there is no fixed recent-event count. Tool-call/result/media groups remain indivisible. An append-only task-wide event archive stores immutable event versions across stage transitions; records are scoped to an Executor context so old-stage observations cannot enter a new stage. Each condensation event explicitly lists the source and prior-condensation IDs it replaces.
- Optional Debug Trace and returned-thinking capture can be enabled from the UI; trace events are redacted and exportable per task.
- Large terminal output is compacted before it reaches the Executor: install/test/build/web-search output gets operation-specific limits (1200/2200/2600/1800 characters respectively), while file reads and unknown commands use remaining room up to the 80% context target. Full output remains retrievable; a complete retrieval replaces its compact receipt in the working history. Context Builder is limited to 20% of the Executor context window and is explicitly asked to rewrite an oversized package up to three times rather than having its output silently clipped. Context Discovery, file loads, ask_model answers and get_tool_result use remaining room without exceeding the 80% target. The LLM used for history summarization is independently selectable alongside Planner and Executor, per provider, and is pinned into each task. If optional document visuals would exceed the budget, extracted text is kept and the visuals are omitted. Deterministic compaction remains the fallback if the optional LLM pass fails or is not smaller.
- `load_file_for_model` is available when the model itself should inspect a file; terminal remains the interface for programmatic processing.

## What's new in 0.6.0

- Replaced the model-facing collection of file/Python/Office/SQLite tools with one persistent Bash terminal.
- Added one rootless Podman container per conversation, created lazily on the first terminal call and reused across messages.
- Added SWE-ReX 1.4.0 `RemoteRuntime`, persistent Bash session `main`, recovery after LocalAgent restarts, and cleanup when a conversation is deleted.
- Added a SQLite migration for sandbox metadata and a dedicated `publish_file` tool for delivering generated files to the user.

## Experimental Planner–Executor review

This branch introduces a two-role review experiment on top of the existing plan-mode controller:

- Planner defaults to `bonsai2.5-27b` and Executor to `qwen3.5:9b`; both can be selected independently in the UI from models available on the active provider. Planner handles plan and stage-prompt formation, stage review/replanning, Context Package generation, and Project Knowledge handoffs/updates. Executor's selected model is used for current-stage execution only. Direct Mode continues to use the separate Direct model selector.
- Planner receives the original goal, the authoritative current plan and stage statuses, completed-stage receipts, the current stage expectation, and the Executor's report. It does not receive the Executor's raw conversation or a bundle of summarized tool receipts.
- Planner is explicitly instructed to direct and review the whole project, not implement it. It may inspect/check results through the task's terminal tool. Checks should be top-level and proportionate: expected files and structure, syntax/build, tests when specified or reported, or basic table/database structure. These checks are advisory, not a hard universal controller gate; useful partial work may be accepted and the next stage/plan adapted.
- Planner tool use is model-directed; no fixed small terminal-call quota is imposed by the review loop. Existing task/tool lifecycle safeguards still apply.
- For software projects, the intended project boundary is the dedicated `/host-workspace/work/<task-id>/` directory. Git operations must stay inside that exact project root and must never initialize or clean a parent/shared workspace or another project.

This is an experimental review-path change, not a claim that every desired isolated Executor-context and automatic per-stage Git rollback behavior has already been completed or validated. See the branch history and remaining integration work before using it for unattended production tasks.

## Architecture

```text
Ollama / llama.cpp LLM provider
   |
   v
LocalAgent agent loop / planner
   |
   v
terminal tool
   |
   v
Sandbox Manager ---- SQLite conversation_sandboxes
   |
   v
SandboxRuntime / SWE-ReX RemoteRuntime
   |
   v
127.0.0.1:<dynamic host port> -> container:8000
   |
   v
rootless Podman container (one per conversation)
   |
   v
persistent Bash session: main
```

The planner does not import Podman or SWE-ReX. It sees the terminal as an ordinary tool and receives the available terminal transcript; the separate exit code remains internal to the controller. Sandbox lifecycle is managed outside the planner.

The container is created on the first `terminal` call for a conversation. It is not created per task or per HTTP request. Its writable container filesystem and Bash shell state survive later messages and LocalAgent restarts. The host's `workspace/work` directory is mounted read-write at `/host-workspace`; this is a deliberate shared workspace boundary, not a full home-directory mount. Do not describe the sandbox as isolated from that host directory.

## Requirements

### Host

- Ubuntu/Linux with Python 3.11+ (the project uses Python 3.12 in its supported development environment).
- Ollama and/or an OpenAI-compatible llama.cpp Router with the configured model(s).
- Rootless Podman configured for the LocalAgent user.
- The existing Podman network `localagent-sandbox-internal-test`.
- The existing image `localhost/localagent-sandbox:ubuntu24.04`.
- The LocalAgent host Python dependencies from `requirements.txt`, including `swe-rex==1.4.0`.

Confirm rootless Podman:

```bash
podman info --format '{{.Host.Security.Rootless}}'
```

Expected output: `true`.

Confirm the pre-created network and image (these commands inspect; they do not change the network):

```bash
podman network inspect localagent-sandbox-internal-test
podman image exists localhost/localagent-sandbox:ubuntu24.04
```

### Container image

The image is based on Ubuntu 24.04 and contains SWE-ReX 1.4.0, Python, Privoxy, Playwright/Chromium, a broad scientific/data stack (NumPy, pandas, SciPy, scikit-learn, Matplotlib), office/document and PDF conversion tools, OpenCV/Pillow/OCR, FFmpeg, CPU-only PyTorch/torchaudio and audio ML libraries, plus a development toolchain including Git, compilers, CMake, Ninja, Node.js/npm and uv. Tesseract includes English, Russian and German data. These packages are installed when building the image, not on each conversation startup. GPU acceleration is intentionally not configured because the conversation container has no GPU passthrough.

Build or rebuild the image from the `container/` directory context:

```bash
podman build \
  -t localhost/localagent-sandbox:ubuntu24.04 \
  -f container/Containerfile \
  container
```

Rebuilding the image does not recreate existing conversation containers. Existing containers continue to use the image layer from which they were created; new conversations use the rebuilt image.

The current image entrypoint starts Privoxy and the SWE-ReX server. The server launcher removes the token from its inherited environment before creating Bash sessions and marks its own process non-dumpable. The LLM does not receive Podman access, the Podman socket, the auth token, or host-port details.

## Installation

```bash
cd /home/<user>/LocalAgent
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python scripts/patch_host_swerex.py
cp .env.example .env
```

The host-side patch step is required as well as the patch inside the container image: LocalAgent is the SWE-ReX client, while the container runs the patched SWE-ReX server. The script only patches the pinned `swe-rex==1.4.0` installation, is safe to rerun, and refuses other versions.

Edit `.env` for the Ollama endpoint/model if required. Sandbox defaults match the prepared host infrastructure. Do not put the SWE-ReX auth token in `.env`: Sandbox Manager generates a separate token per conversation and stores it in SQLite.

## LLM providers

The initial provider is selected by `LLM_PROVIDER` (default: `ollama`). The web interface also has a server selector for switching between Ollama and the OpenAI-compatible `llama-server` endpoint at runtime; the selected provider is persisted in application settings. Switching is rejected while tasks are queued, running, or cancelling. Paused and interrupted tasks pin their original provider, model, and context size in the checkpoint, and resume on that same backend even after the active server is changed. The model selector lists models from the active server, and Ollama/llama.cpp selections are stored independently. The separate `ask_model` tool always uses the fixed `gemma4-12b` model through the llama.cpp Router, regardless of the primary provider. When the primary task is running on Ollama, LocalAgent sends `keep_alive=0` for the task's actual model and waits until `/api/ps` confirms it is no longer resident before starting Gemma. The next primary request reloads its pinned model normally.

For llama.cpp:

```dotenv
LLM_PROVIDER=llama_cpp
LLAMA_CPP_URL=http://127.0.0.1:8081/v1
LLAMA_CPP_MODEL=/home/buzuck/AI/Bonsai2/models/27B/Ternary-Bonsai-2-27B-PTQ1_0.gguf
LLAMA_CPP_CONTEXT=32768
LLAMA_CPP_TIMEOUT=600
LLAMA_CPP_AUX_MODEL=gemma4-12b
```

`LLAMA_CPP_MODEL` is only the initial selection fallback. The canonical model identifier is read from `GET /v1/models`; the UI model selector remains authoritative. The adapter uses `POST /v1/chat/completions`, Server-Sent Events, OpenAI function tools, and maps the response into LocalAgent's internal response contract. Cancellation closes the active HTTP response. llama.cpp owns model lifetime, so the unload action reports that unloading is not supported instead of pretending the model was unloaded.

The llama.cpp adapter uses OpenAI-compatible multimodal content parts: images and sampled video frames are sent as `image_url` data URLs, and normalized mono 16 kHz WAV audio is sent as `input_audio`. The server/model must have the matching multimodal projector and chat template enabled; a text-only model cannot process these payloads. Debug traces redact media bytes. `LLAMA_CPP_AUX_MODEL` selects the Router model used by `ask_model` (default `gemma4-12b`). The main provider and model selector remain independent from this fixed auxiliary route.

## Configuration

| Setting | Default | Purpose |
|---|---|---|
| `SANDBOX_ENABLED` | `true` | Enables the new conversation sandbox |
| `PODMAN_PATH` | `podman` | Podman executable |
| `SANDBOX_IMAGE` | `localhost/localagent-sandbox:ubuntu24.04` | Prepared sandbox image |
| `SANDBOX_NETWORK` | `localagent-sandbox-internal-test` | Existing internal Podman network |
| `SANDBOX_CPUS` | `2` | Container CPU limit |
| `SANDBOX_MEMORY` | `4g` | Container memory limit |
| `SANDBOX_CONTAINER_PORT` | `8000` | SWE-ReX port inside the container |
| `SWEREX_TIMEOUT` | `10` | RemoteRuntime connection timeout, seconds |
| `SANDBOX_PROXY_REQUIRED` | `true` | Require the shared Xray container lifecycle check before sandbox creation |
| `XRAY_PROXY_CONTAINER` | `localagent-xray-proxy` | Existing shared proxy container name |
| `DEBUG_LLM_TRACE` | `false` | Enable task-scoped Debug Trace by default |
| `DEBUG_LLM_THINKING` | `false` | Store only thinking text actually returned by Ollama, and only when trace is enabled |

Podman publishes the internal port as `127.0.0.1::8000`; Podman selects the host port. LocalAgent reads the actual port from `podman inspect`. The token is passed as `SWEREX_AUTH_TOKEN` to the container at creation time.

## Running

Web interface:

```bash
source .venv/bin/activate
python -m agent.web
```

CLI:

```bash
source .venv/bin/activate
python -m agent.cli
```

The web service binds to `127.0.0.1` by default. Do not expose it to a LAN or the public internet without adding authentication and reviewing the threat model.

## Agent computer tools

The model-facing tool catalog is intentionally small:

- `terminal` — the only computer interface. It runs Bash commands in the persistent Linux container and supports waiting, interactive input, and interruption through the same tool. Operation IDs and terminal lifecycle details remain internal.
- `load_file_for_model` — direct model inspection of supported files at readable container paths. Text documents are delivered in sequential paragraph-aware chunks (`start`/`length`, `next_start`); use terminal and installed libraries for programmatic processing. Video is represented by sampled timestamped frames; its first 30 seconds of audio are attached only with a Gemma 4 model when an audio stream is present. Direct audio input is currently Gemma 4-only.
- `publish_file` — transfers a finished file from the container to the host download area. The controller chooses a unique filename and never overwrites an existing download.
- Web search runs inside the container through `web-search "query"`; use `--json` for structured results and `--help` for its options. It supports engine, region, result-limit, timeout, and Safe Search settings.
- Browser automation runs inside the container through Python Playwright and the installed Chromium. It supports rendered pages, JavaScript, DOM inspection, interactions, forms, and downloads.
- HTTP clients are installed in the container. The `localagent_http` package exposes requests/httpx and an aiohttp wrapper whose `ClientSession` enables environment-proxy support by default.
- `get_tool_result` — retrieves sequential character ranges from a previously archived tool result using its returned `result_id`.

There are no model-facing `read_file`, `write_file`, `run_python`, Excel, Word, SQLite, copy, move, or delete tools. Those operations are performed with Bash and ordinary Linux/Python utilities inside the container. Only the current tool protocol is supported; pending calls from retired tool schemas are not migrated or replayed. `load_file_for_model` is the exception for direct model inspection of supported files, not a substitute for programmatic processing.

Shell state persists: `cd`, exported variables, shell functions, and files remain available in later terminal calls in the same conversation. Do not reset the working directory unless the task requires it. Install packages inside the container when necessary; the container is persistent for the life of the conversation.

### User attachments

Attachments are transferred into `/workspace/uploads/` in the conversation container through SWE-ReX file upload; their source attachment directories are not bind-mounted. The separate shared `/host-workspace` bind mount is documented in the sandbox section above. The original attachment remains available to the multimodal/document context as before. Files over 12 MB are not staged into the container by this integration.

### Publishing generated files

Call `publish_file` only when a finished artifact must be downloadable by the user. The tool copies the file to the host `workspace/downloads/` area and returns `/api/files/<relative-path>`. The current transfer limit is 8 MB per file. Ordinary file editing and copying inside the container should use Bash.

## Lifecycle and recovery

- One conversation ID maps to one container using label `localagent.task_id=<conversation_id>`.
- The mapping, container ID/name, host port, auth token, session name, status, and timestamps are stored in SQLite table `conversation_sandboxes`.
- Startup migration creates this table without deleting or rewriting existing conversation/task tables.
- On LocalAgent startup, `restore_all()` reconnects to recorded containers. It never creates a replacement for a missing recorded container.
- If a recorded container is stopped, Sandbox Manager starts that same container. Its filesystem remains; the old Bash process is gone, so session `main` is recreated.
- If the container is running, `create_session(main)` is attempted. `SessionExistsError` means the session survived and is accepted. `SessionDoesNotExistError` during execution triggers one controlled session recreation and retry.
- A missing container, invalid token, failed server health check, or other unrecoverable condition is reported; LocalAgent does not silently replace the container and lose files.
- Temporary HTTP/client disconnects and LocalAgent shutdown do not call `RemoteRuntime.close()` and do not remove the container.
- Deleting a conversation closes `main` if possible, removes only its labelled container, removes its sandbox DB record, and cleans up that conversation's managed uploaded attachments. The base image, other containers, and already-published downloads are not removed.

## Network and security model

The existing network configuration is intentionally not changed by this patch:

- Sandbox containers attach to `localagent-sandbox-internal-test`.
- The network is the already-configured internal bridge.
- Xray remains in its separate infrastructure container.
- Privoxy listens inside the sandbox on `127.0.0.1:8118` and forwards through the existing SOCKS5 route.
- Proxy environment variables are configured in the image; direct internet access is blocked by the existing network policy.
- The LocalAgent host connects to the published SWE-ReX port through loopback only.

Podman is controlled only by Sandbox Manager. The model receives no Podman CLI tool and no Podman socket. The container runs rootless on the host; container root is not host root. The server auth token is not stored in Podman labels, prompts, tool results, or ordinary LocalAgent logs. The container launcher scrubs the token from the initial environment and protects the SWE-ReX server process before it starts Bash sessions.

The full isolation boundary (host, LAN, router, other containers, process inspection, and all network paths) has not been independently penetration-tested by this patch. Do not treat the network or container security review as complete without running those tests on the target host.

## Resource limits and known limitations

- CPU limit: 2 cores.
- Memory limit: 4 GB.
- **Writable disk quota of 10 GB is not implemented.** No file-size scan is used as a substitute for a filesystem quota. A real quota requires separate host filesystem/storage configuration and is not applied automatically.
- Files in the container's writable Podman layer are deleted with the conversation/container. Files under the explicit `/host-workspace` bind mount live in `workspace/work` on the host and are not deleted with the container.
- A container that has been manually removed or whose storage is corrupted is not automatically reconstructed.

## Tests

Run the test suite in the project virtual environment:

```bash
python -m py_compile agent/*.py container/swerex_server.py
pytest -q
```

Unit tests mock Podman and SWE-ReX. A full integration test requires the configured rootless Podman host, the prepared image, the existing internal network, and the SWE-ReX server. The full container lifecycle and network isolation must be tested on the target host before treating the migration as production-ready.

## Project layout

```text
agent/
  core.py                 # agent loop, planner integration, prompts
  db.py                   # SQLite schema and sandbox metadata
  sandbox_runtime.py      # SandboxRuntime protocol + SWE-ReX adapter
  sandbox_manager.py      # rootless Podman lifecycle and recovery
  tools.py                # model-facing tool catalog and dispatch
  planning.py             # planner and acceptance evidence
  web.py                  # web UI/API and published-file downloads
container/
  Containerfile            # prepared Ubuntu 24.04 image
  entrypoint.sh            # secure SWE-ReX supervisor entrypoint
  swerex_server.py         # token scrubbing, Privoxy and SWE-ReX startup
  requirements.txt         # container dependencies
  privoxy.conf             # existing proxy route
```


## Terminal waiting, monitoring, and recovery

The model-facing computer interface is a single `terminal` tool. It does not see terminal pools, operation IDs, polling tools, or separate input/interrupt tools. While the persistent Bash command is running, an empty `command` means wait, ordinary text is sent as input to the foreground process, and Ctrl+C (`\\u0003`) interrupts it. After the command finishes, the next non-empty call starts a new Bash command.

LocalAgent polls SWE-ReX internally and waits through periods with no output. It does not return control to the main LLM just because the terminal is silent, and the model does not need to issue repeated empty `terminal` calls. At the configured wait checkpoint, if the operation is still active, LocalAgent starts a separate diagnostic-agent cycle.

The diagnostic agent has its own system prompt and a restricted tool set. It receives the complete original command and a compact, human-readable diagnostic report rather than raw Podman/host output. The report separates confirmed facts, observations and limitations; each fact has an evidence ID, source, timestamp and scope. Container-wide CPU/memory/process data is explicitly not treated as evidence about one operation. The collector refreshes the SWE-ReX operation state and recomputes elapsed/idle time from wall-clock timestamps on every diagnostic sample.

The diagnostic agent does not receive the original user task and cannot invoke recovery actions directly. It can request another sample, or use "diagnostic_terminal" to run one allow-listed read-only command in a separate SWE-ReX session named "diagnostic". Commands run as the unprivileged "localagent-diagnostic" account through "setpriv" with inherited capabilities and environment dropped. The tool accepts only a small set of inspection commands; it does not expose an unrestricted shell. The main Bash PTY is never used for diagnostic commands. The account can read only files permitted by normal container filesystem permissions; it cannot write to the shared workspace or signal root-owned processes.

Recovery is proposal-based. The LLM must reference evidence IDs; the Python controller verifies that those IDs exist and belong to the current operation. An interrupt is approved only after a reached command hard timeout, or after at least 15 minutes without terminal output, repeated samples at least 15 seconds apart, and a successful read-only diagnostic inspection. Silence and resource metrics alone never authorize interruption. Bash reset and container restart are not exposed as LLM tools; they remain controller-owned escalation paths after independent runtime/session checks. Runtime unresponsiveness is treated as uncertainty, not proof that the command is hung.

**Image rebuild required:** the sandbox image must include the "localagent-diagnostic" system account added by this patch. Rebuild it before testing the diagnostic terminal; existing containers keep their previous image and do not acquire the account automatically.

- `TERMINAL_IDLE_TIMEOUT_SECONDS=300`: silence interval used to classify a running operation as silent and trigger diagnostic review; silence alone does not interrupt it.
- `TERMINAL_MAX_WAIT_SECONDS=300`: maximum duration of one internal wait cycle before the diagnostic checkpoint.
- `TERMINAL_POLL_INTERVAL_SECONDS=2`: interval between internal SWE-ReX operation checks.

These settings do not impose a hard execution timeout. The optional `timeout` argument remains a separate per-command hard timeout; without it, a command has no command-level deadline.

The diagnostic agent only reports back to the main agent when it performed a recovery action. A Bash-session reset preserves the container and workspace files but loses shell variables, functions, and processes; the interrupted command may have made partial file changes and must be checked. A container restart preserves the existing container's writable filesystem and the shared `/host-workspace` mount, but loses running processes and may leave an installation or other command incomplete. If diagnostics only confirm that a command is still working and choose to wait, the main agent receives the ordinary terminal result without extra diagnostic narration.


## Planning and context lifecycle (0.7.2)

- The production LLM chooses Direct or Plan. Repeated tool failures trigger a second model decision; they do not automatically force Plan.
- New plan stages use only `pending`, `in_progress`, `completed`, `skipped`, and `question`. A skipped stage is resolved. A question pauses the task and is resumed when the user replies. The final answer is outside the plan.
- Ordinary stages do not require a fresh tool call solely to become completed. A declared machine-checkable `acceptance_check` remains a hard gate.
- Context budgeting counts the active tool schema, estimates image/audio/video payloads and reserves output tokens. Stable-ID deduplication runs at every safe boundary; around 60%, the controller records a deterministic growth forecast; at the configured compaction threshold (80% by default), the controller compacts older logical interactions. The retained tail is counted in interactions rather than API messages, and tool calls remain paired with their results. Real user-authored messages from the active task are never truncated or archived by this compactor; tool-generated media stays attached to its tool interaction.
- `load_file_for_model` estimates text and multimodal context cost before attaching content. If Ollama still reports context overflow, the failed payload is removed from the next model request and a clear retry/splitting instruction is returned.


## Model file input

load_file_for_model sizes each text chunk from the remaining Executor context, targeting at most 80% of the model window after accounting for the current conversation, tool schemas, attached media and the configured response reserve. A single extraction can return up to 1,000,000 characters, and larger documents are read sequentially with start/length/next_start. Optional document visuals are omitted when they would push the text-plus-media payload over the 80% target. ask_model is a separate auxiliary-model call and retains its own approximately 32k-token input limit; its answer is separately capped to the remaining Executor context.

- Images: PNG, JPEG, WebP and GIF; 12 MB per file.
- Audio: mono 16 kHz, 32-bit float WAV after FFmpeg normalization; maximum 30 seconds and 12 MB source file.
- Video: maximum 60 seconds and 100 MB source file; sampled at up to 1 frame/second, no more than 60 frames, normalized to compact 320 px JPEG frames. For Gemma 4, up to 30 seconds of soundtrack is separately normalized as audio.
- Documents: up to 50 MB. PDF text is extracted and pages containing scans, embedded images or substantial vector graphics are rendered as visual attachments. DOCX/XLSX text is extracted and embedded images are attached when available. Visual extraction is capped at 12 images per document; text and visuals are checked together against the current Executor's 80% context target, with visuals dropped first when necessary to preserve extracted text. Native XLSX chart objects are currently reported but not rasterized, so use terminal/LibreOffice for their visual rendering.

Browser uploads are stored unchanged under workspace/work and are exposed inside the conversation container as /host-workspace/<filename>. The user message tells the agent to load each file with load_file_for_model; the original prompt is included only once, and the file is not also duplicated as a direct attachment. Unsupported formats and over-budget files are reported explicitly.

Ollama adapter compatibility is intentionally not probed by this implementation; media transport is based on the configured model-family assumptions and should be validated separately.


## Experimental Planner–Executor Project Knowledge

Plan-mode projects now have a persistent SQLite Project registry and a bind-mounted Project Root shared by tasks that are explicitly assigned the same `project_id`. Project Knowledge is stored in `.localagent/knowledge/` as Planner-owned Markdown (`project_brief.md`, `architecture.md`, `contracts.md`, `decisions.md`, `handoffs/`, and `manifest.md`). The first multi-stage plan initializes the knowledge folder; after an accepted stage, the Planner LLM prepares a handoff and proposes full Markdown replacements only for affected current documents. The files are saved in the project workspace and included in the controller's Git checkpoint. Context Builder creates a stage-specific package from the knowledge in a clean LLM call; the Executor still verifies uncertain knowledge against the actual project files. Context Discovery is exposed as an isolated Executor tool for Project-linked tasks and its answer is bounded by the remaining Executor context; project-selection UI/API remain follow-up integration work. Simple Mode remains on its existing task-scoped flow.


### Context Discovery and selecting a Project for a new task

Plan-mode Executor can call `discover_project_context(query)` to retrieve a compact, relevant answer from the linked Project's current knowledge and accepted handoffs. The lookup runs in a separate clean LLM call with the Planner model; the Executor receives only the answer, not the complete knowledge corpus. The tool is hidden in Direct/Simple mode and for tasks without a registered Project. As with the Context Package, knowledge can be stale and source-level facts must be checked against the actual files.

The backend `Agent.submit(..., project_id=<existing-project-id>)` accepts a Project selection when starting a new task; `Agent.list_projects(conversation_id=None)` returns active projects for a picker, and `Agent.get_task_project(task_id)` resolves a task's Project. `db.create_task(..., project_id=...)` validates that the Project exists and is active. When no project is selected, the first successful Planner plan creates a new persistent Project. A UI/API endpoint to expose these methods to the frontend is still not included in this repository integration.


## Serena semantic code navigation

For Direct and Plan tasks, LocalAgent can start the host-installed Serena CLI lazily as a task-scoped MCP stdio subprocess. Serena tool names, descriptions, and JSON schemas are discovered from the live server. Planner and Executor receive semantic navigation, diagnostics, and symbol-edit tools; Context Builder receives navigation and diagnostics only. LocalAgent translates project paths internally and keeps its existing terminal and file tools as the fallback when Serena is unavailable.

Serena is optional and is not required for application startup. The default executable is `~/.local/share/uv/tools/serena-agent/bin/serena`; set `SERENA_COMMAND` in `.env` when it is installed elsewhere. The Serena Dashboard remains enabled, but LocalAgent does not open a browser automatically. Serena's generated `.serena/project.yml` is configured to include the optional `get_diagnostics_for_symbol` tool; LocalAgent does not use Serena's `fixed_tools` setting.
