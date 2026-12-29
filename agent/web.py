from pathlib import Path
from contextlib import asynccontextmanager
import json
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from typing import Literal
import uvicorn
from . import db
from .config import settings, PROJECT_ROOT
from .core import agent, initialize, _workspace_directory_name
from .version import VERSION
from .attachments import save_uploads_to_host_workspace, cleanup_conversation_attachments
from .sandbox_manager import sandbox_manager, SandboxError

@asynccontextmanager
async def lifespan(_: FastAPI):
    initialize()
    yield


app = FastAPI(title="LocalAgent", version=VERSION, lifespan=lifespan)
STATIC = Path(__file__).resolve().parent.parent / "static"
app.mount("/static", StaticFiles(directory=STATIC), name="static")

class ConversationCreate(BaseModel):
    title: str = Field(default="Новый диалог", max_length=100)

class ConversationRename(BaseModel):
    title: str = Field(min_length=1, max_length=100)

class AttachmentInput(BaseModel):
    name: str = Field(min_length=1, max_length=180)
    mime_type: str = Field(default="application/octet-stream", max_length=120)
    data_base64: str = Field(min_length=1, max_length=140_000_000)

class MessageCreate(BaseModel):
    content: str = Field(default="", max_length=20000)
    reasoning: bool = True
    initial_mode: Literal["auto", "planned", "simple"] = "auto"
    project_id: str | None = None
    attachments: list[AttachmentInput] = Field(default_factory=list, max_length=5)

class ProjectCreate(BaseModel):
    name: str = Field(min_length=1, max_length=120)

class ModelSelect(BaseModel):
    model: str = Field(min_length=1, max_length=200)

class AgentModelsSelect(BaseModel):
    planner_model: str = Field(min_length=1, max_length=200)
    executor_model: str = Field(min_length=1, max_length=200)
    summary_model: str | None = Field(default=None, min_length=1, max_length=200)

class ProviderSelect(BaseModel):
    provider: str = Field(min_length=1, max_length=20)



class DebugTraceSettings(BaseModel):
    enabled: bool
    thinking: bool = False

class ContextCompactionSettings(BaseModel):
    threshold_percent: int = Field(ge=50, le=95)

class ProjectCleanupRequest(BaseModel):
    confirm: bool = False
    older_than_days: int = Field(default=30, ge=30, le=3650)

@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")

@app.get("/api/version")
def version():
    return {"name": "LocalAgent", "version": VERSION}

@app.get("/api/files/{relative_path:path}")
def download_published_file(relative_path: str):
    root = settings.workspace_path.resolve()
    downloads = root / "downloads"
    if downloads.is_symlink():
        raise HTTPException(404, "File not found")
    if "\x00" in relative_path or Path(relative_path).is_absolute():
        raise HTTPException(404, "File not found")
    raw_candidate = downloads / relative_path
    current = downloads
    for part in Path(relative_path).parts:
        if part in {"", ".", ".."}:
            raise HTTPException(404, "File not found")
        current = current / part
        if current.is_symlink():
            raise HTTPException(404, "File not found")
    candidate = raw_candidate.resolve()
    try:
        candidate.relative_to(downloads.resolve())
    except ValueError:
        raise HTTPException(404, "File not found")
    if not candidate.is_file():
        raise HTTPException(404, "File not found")
    return FileResponse(candidate, filename=candidate.name)


@app.get("/api/conversations")
def conversations():
    return db.list_conversations()

@app.post("/api/conversations")
def create_conversation(payload: ConversationCreate):
    return db.create_conversation(payload.title)

@app.patch("/api/conversations/{cid}")
def rename_conversation(cid: str, payload: ConversationRename):
    if not db.get_conversation(cid):
        raise HTTPException(404, "Conversation not found")
    title = payload.title.strip()
    if not title:
        raise HTTPException(400, "Название не может быть пустым")
    db.rename_conversation(cid, title)
    return db.get_conversation(cid)

@app.delete("/api/conversations/{cid}")
def delete_conversation(cid: str):
    if not db.get_conversation(cid):
        raise HTTPException(404, "Conversation not found")

    active_statuses = {"queued", "running", "paused", "cancelling"}
    active = [
        task for task in db.list_tasks(cid)
        if task["status"] in active_statuses
    ]
    if active:
        raise HTTPException(
            409,
            "В этом диалоге есть активные задачи. "
            "Дождитесь их завершения или отмените их перед удалением.",
        )

    try:
        sandbox_manager.delete(cid)
    except SandboxError as exc:
        raise HTTPException(500, f"Не удалось удалить sandbox диалога: {exc}") from exc
    try:
        attachment_cleanup = cleanup_conversation_attachments(cid)
    except OSError as exc:
        raise HTTPException(500, "Не удалось полностью удалить вложения диалога; повторите удаление.") from exc
    db.delete_conversation(cid)
    return {"ok": True, "attachments_removed": attachment_cleanup["removed"]}

@app.get("/api/conversations/{cid}/messages")
def messages(cid: str):
    if not db.get_conversation(cid):
        raise HTTPException(404, "Conversation not found")
    result = db.get_messages(cid)
    for message in result:
        # Stable event IDs are controller/checkpoint metadata, not public chat fields.
        message.pop("event_id", None)
        message.pop("_event_id", None)
        message["attachments"] = [
            {key: item.get(key) for key in ("name", "mime_type", "kind", "size_bytes")}
            for item in message.get("attachments", []) if isinstance(item, dict)
        ]
    return result

@app.post("/api/conversations/{cid}/messages")
def send_message(cid: str, payload: MessageCreate):
    if not db.get_conversation(cid):
        raise HTTPException(404, "Conversation not found")
    try:
        uploads = save_uploads_to_host_workspace([item.model_dump() for item in payload.attachments])
        content = payload.content.strip()
        if not content and not uploads:
            raise ValueError("Напишите сообщение или прикрепите файл")
        display_content = content or "Проанализируй прикреплённые материалы."
        for item in uploads:
            display_content += (
                f"\n\n[Файл пользователя: {item['name']}; размер: {item['size_bytes']} байт. "
                f"Оригинал сохранён в workspace/work и доступен в контейнере по пути "
                f"{item['container_path']}. Перед анализом вызови load_file_for_model "
                "для этого пути. Текст запроса пользователя уже передан выше — не добавляй его повторно.]"
            )
        # The file itself is loaded through load_file_for_model on the agent's
        # next turn; do not also attach a second copy to the same Ollama request.
        if payload.project_id:
            task = agent.submit(
                cid, display_content, reasoning=payload.reasoning,
                project_id=payload.project_id, initial_mode=payload.initial_mode,
            )
        else:
            task = agent.submit(cid, display_content, reasoning=payload.reasoning, initial_mode=payload.initial_mode)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return task

def _fallback_activity(task: dict) -> str:
    status = task.get("status", "")
    return {
        "queued": "Ожидает запуска",
        "running": "Выполняется",
        "paused": "Приостановлена",
        "interrupted": "Прервана; можно продолжить",
        "completed": "Задача завершена",
        "failed": "Завершилась с ошибкой",
        "cancelled": "Задача отменена",
    }.get(status, "Состояние неизвестно")

def _parse_json_dict(value):
    try:
        parsed = json.loads(value or "{}")
    except (TypeError, json.JSONDecodeError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _checkpoint_tool_receipt(checkpoint, operation):
    """Recover a tool receipt after its duplicate journal payload was acknowledged."""
    operation_id = operation.get("operation_id")
    tool_name = operation.get("tool_name")
    if not operation_id or not isinstance(checkpoint, dict):
        return None
    expected_event_id = f"tool-operation:{operation_id}"
    candidates = []
    messages = checkpoint.get("messages")
    if isinstance(messages, list):
        candidates.extend(messages)
    archive = checkpoint.get("event_archive")
    if isinstance(archive, list):
        candidates.extend(
            entry.get("message") for entry in archive
            if isinstance(entry, dict) and entry.get("type") == "message"
        )
    for message in reversed(candidates):
        if (
            isinstance(message, dict)
            and message.get("role") == "tool"
            and message.get("tool_name") == tool_name
            and message.get("_event_id") == expected_event_id
        ):
            content = message.get("content")
            if isinstance(content, str):
                if tool_name == "terminal":
                    internal = message.get("_localagent_internal")
                    recovered = dict(internal) if isinstance(internal, dict) else {}
                    recovered["_terminal_text"] = content
                    result_id = recovered.get("result_id")
                    archived_results = checkpoint.get("tool_result_archive")
                    archived_receipt = (
                        _parse_json_dict(archived_results.get(result_id))
                        if isinstance(result_id, str) and isinstance(archived_results, dict)
                        else {}
                    )
                    archived_output = archived_receipt.get("content")
                    if (
                        archived_receipt.get("tool_name") == tool_name
                        and isinstance(archived_output, str)
                    ):
                        # The active transcript may be clipped for the model;
                        # the durable safe archive retains the complete output.
                        recovered["_terminal_output"] = archived_output
                    else:
                        recovered.setdefault("_terminal_output", content)
                    return recovered
                try:
                    parsed = json.loads(content)
                    return parsed if isinstance(parsed, dict) else {"output": content}
                except (TypeError, json.JSONDecodeError):
                    return {"output": content}
            if isinstance(content, dict):
                return content
            return {"output": str(content or "")}
    return None


def _operation_status(operation, checkpoint=None):
    raw_result = operation.get("result_json")
    if operation.get("status") == "running":
        result = _parse_json_dict(raw_result) if raw_result else _checkpoint_tool_receipt(checkpoint, operation)
        if str(operation.get("tool_name") or "") == "terminal" and isinstance(result, dict):
            state = str(result.get("state") or "running")
            detail = {
                "running": "Терминальная команда продолжает выполняться",
                "waiting_input": "Терминал ожидает интерактивный ввод",
                "completed": "Терминальная команда завершилась; обновление журнала ожидается",
                "interrupted": "Терминальная команда прервана",
                "timed_out": "Терминальная команда остановлена по тайм-ауту",
                "failed": "Терминальная операция завершилась с ошибкой runtime",
            }.get(state, "Терминальная операция выполняется")
            return "running", detail
        return "running", "Выполняется; результат ещё не сохранён"
    if not raw_result:
        recovered = _checkpoint_tool_receipt(checkpoint, operation)
        if recovered is None:
            return "unknown", "Запись не содержит сохранённого результата; выполнение не подтверждено"
        result = recovered
    else:
        result = _parse_json_dict(raw_result)
    if not result and str(raw_result).strip() not in {"{}", "null"}:
        return "unknown", "Не удалось разобрать сохранённый результат"
    error_record = result.get("__localagent_tool_error__")
    if isinstance(error_record, dict):
        return "failed", str(error_record.get("error") or "Ошибка инструмента")[:500]
    if result.get("error") or result.get("ok") is False:
        return "failed", str(result.get("error") or "Инструмент вернул ошибку")[:500]
    if str(operation.get("tool_name") or "") == "terminal":
        # Journal status tracks the remote operation lifecycle, not success.
        # Non-zero exit codes are ordinary terminal output for the LLM.
        state = str(result.get("state") or "unknown")
        detail = {
            "running": "Терминальная команда продолжает выполняться",
            "waiting_input": "Терминал ожидает интерактивный ввод",
            "completed": "Терминальная команда завершилась",
            "interrupted": "Терминальная команда прервана",
            "timed_out": "Терминальная команда остановлена по тайм-ауту",
            "failed": "Терминальная операция завершилась с ошибкой runtime",
        }.get(state, "Вызов терминала завершён")
        if result.get("exit_code") is not None:
            detail += f"; exit_code={result.get('exit_code')}"
        return "completed", detail[:500]
    if result.get("timed_out") is True:
        return "failed", "Выполнение завершилось по тайм-ауту"
    if "exit_code" in result and result.get("exit_code") not in (0, None):
        return "failed", f"Инструмент завершился с exit_code={result.get('exit_code')}"
    useful = []
    for key in ("path", "destination_path", "database_path", "table", "rows_written", "rows_imported", "rows_exported", "bytes_written", "returned_rows", "table_count", "created", "deleted"):
        if key in result and result[key] is not None:
            useful.append(f"{key}={result[key]}")
    if result.get("truncated") is True:
        useful.append("результат сокращён по лимиту вывода")
    preview = "; ".join(useful) if useful else "Операция завершена; сохранён результат инструмента"
    if str(raw_result).strip() == "null":
        return "unknown", "Результат инструмента равен null; полезный эффект не подтверждён"
    return "completed", preview[:500]


def _operation_activity(operation):
    args = _parse_json_dict(operation.get("arguments_json"))
    pieces = []
    for key in ("path", "source_path", "destination_path", "database_path", "excel_path", "table_name", "sheet_name", "action"):
        value = args.get(key)
        if isinstance(value, (str, int, float)) and str(value).strip():
            text = " ".join(str(value).split())
            pieces.append(f"{key}={text[:90]}")
        if len(pieces) >= 3:
            break
    return str(operation.get("tool_name") or "Инструмент") + (" · " + "; ".join(pieces) if pieces else "")


def _pause_report(task, checkpoint):
    operations = db.list_tool_operations(task["id"], limit=100)
    statuses = {"completed": [], "failed": [], "running": [], "unknown": []}
    for operation in reversed(operations):
        status, detail = _operation_status(operation, checkpoint)
        activity = _operation_activity(operation)
        statuses[status].append(f"{activity} — {detail}")
    reason_map = {
        "tool_call_limit": "Достигнут лимит вызовов инструментов.",
        "iteration_budget": "Исчерпан бюджет итераций.",
        "loop_detected": "Сработала защита от повторяющихся действий.",
        "consecutive_tool_failures": "Слишком много последовательных ошибок инструментов.",
        "needs_user_input": "Ожидается уточнение пользователя.",
        "terminal_diagnostic_llm_unavailable": (
            "Диагностика терминала приостановлена из-за недоступности LLM. "
            "При возобновлении сначала будет проверена исходная операция и Bash-сессия."
        ),
        "terminal_recovery_unverified": (
            "Работоспособность терминала не подтверждена. Основной агент не продолжает работу "
            "до успешного восстановления Bash-сессии."
        ),
        "completion_review_failed": "Не удалось подтвердить завершение задачи.",
    }
    reason = reason_map.get(checkpoint.get("pause_reason"), "Задача приостановлена.")
    sections = [reason]
    clarification = checkpoint.get("clarification")
    if checkpoint.get("pause_reason") == "needs_user_input" and isinstance(clarification, dict):
        question = str(clarification.get("question") or checkpoint.get("pending_question") or "").strip()
        if question and not clarification.get("resolved"):
            sections.append("Вопрос агента — ответьте обычным сообщением в этом диалоге:\n" + question)
    if statuses["completed"]:
        sections.append("Завершённые вызовы инструментов (это не означает, что каждая команда вернула нулевой exit code или что цель задачи достигнута):\n- " + "\n- ".join(statuses["completed"][-8:]))
    if statuses["failed"]:
        sections.append("Ошибки:\n- " + "\n- ".join(statuses["failed"][-8:]))
    if statuses["running"]:
        sections.append("Операции, которые ещё отмечены как выполняющиеся:\n- " + "\n- ".join(statuses["running"][-5:]))
    if statuses["unknown"]:
        sections.append("Результат не подтверждён:\n- " + "\n- ".join(statuses["unknown"][-5:]))
    plan = checkpoint.get("plan")
    steps = plan.get("steps", []) if isinstance(plan, dict) else []
    if steps:
        done = [str(step.get("description", step.get("id", "этап"))) for step in steps if isinstance(step, dict) and step.get("status") == "completed"]
        remaining = [str(step.get("description", step.get("id", "этап"))) for step in steps if isinstance(step, dict) and step.get("status") != "completed"]
        sections.append("Этапы плана:\n- Завершены: " + ("; ".join(done[-10:]) if done else "нет подтверждённых") + "\n- Остались: " + ("; ".join(remaining[-10:]) if remaining else "нет"))
    sections.append("Статистика журнала: " + ", ".join(f"{name}={len(items)}" for name, items in statuses.items()) + f"; показано до {len(operations)} последних операций.")
    return "\n\n".join(sections)[:8000]


@app.get("/api/tasks/{tid}/execution")
def task_execution(tid: str):
    """Return a bounded, UI-safe summary of durable execution state and events."""
    task = db.get_task(tid)
    if not task:
        raise HTTPException(404, "Task not found")
    try:
        checkpoint = json.loads(task.get("checkpoint_json") or "{}")
    except (TypeError, json.JSONDecodeError):
        checkpoint = {}
    if not isinstance(checkpoint, dict):
        checkpoint = {}
    task_state = checkpoint.get("task_state")
    if not isinstance(task_state, dict):
        task_state = {}
    events = checkpoint.get("execution_events")
    if not isinstance(events, list):
        events = []
    plan = checkpoint.get("plan")
    steps = plan.get("steps", []) if isinstance(plan, dict) else []
    plan_summary = None
    if steps:
        plan_summary = {
            "goal": str(plan.get("goal") or "")[:500],
            "status": str(plan.get("status") or "unknown"),
            "total_steps": len(steps),
            "completed_steps": sum(1 for step in steps if isinstance(step, dict) and step.get("status") == "completed"),
            "remaining_steps": [str(step.get("description") or step.get("id") or "этап")[:200]
                                 for step in steps if isinstance(step, dict) and step.get("status") != "completed"][:12],
            "steps": [
                {
                    "id": str(step.get("id") or f"step-{index + 1}")[:80],
                    "description": str(step.get("description") or step.get("id") or "Этап")[:300],
                    "status": str(step.get("status") or "pending")[:40],
                }
                for index, step in enumerate(steps[:50]) if isinstance(step, dict)
            ],
        }
    return {
        "task_id": tid,
        "phase": str(checkpoint.get("phase") or "unknown"),
        "activity": str(checkpoint.get("activity") or "")[:320],
        "task_state": {
            "actions_total": int(task_state.get("actions_total", 0) or 0),
            "actions_succeeded": int(task_state.get("actions_succeeded", 0) or 0),
            "actions_failed": int(task_state.get("actions_failed", 0) or 0),
            "successful_tools": list(task_state.get("successful_tools", []))[:50],
            "failed_categories": task_state.get("failed_categories", {}) if isinstance(task_state.get("failed_categories"), dict) else {},
            "last_error": task_state.get("last_error"),
            "unresolved_errors": list(task_state.get("unresolved_errors", []))[-10:],
        },
        "events": events[-30:],
        "plan": plan_summary,
    }


@app.get("/api/tasks/{tid}/operations")
def task_operations(tid: str, limit: int = 50, offset: int = 0):
    task = db.get_task(tid)
    if not task:
        raise HTTPException(404, "Task not found")
    if not 1 <= limit <= 200 or not 0 <= offset <= 1_000_000:
        raise HTTPException(400, "limit must be 1..200 and offset 0..1000000")
    records = db.list_tool_operations(tid, limit=limit, offset=offset)
    try:
        checkpoint = json.loads(task.get("checkpoint_json") or "{}")
    except (TypeError, json.JSONDecodeError):
        checkpoint = {}
    if not isinstance(checkpoint, dict):
        checkpoint = {}
    items = []
    total_chars = 0
    for record in records:
        status, detail = _operation_status(record, checkpoint)
        item = {
            "operation_id": record.get("operation_id"), "tool_name": record.get("tool_name"),
            "status": status, "status_detail": detail[:500], "activity": _operation_activity(record),
            "created_at": record.get("created_at"), "updated_at": record.get("updated_at"),
        }
        total_chars += sum(len(str(value)) for value in item.values())
        if total_chars > 30_000:
            break
        items.append(item)
    total = db.count_tool_operations(tid)
    return {"task_id": tid, "operations": items, "total": total, "offset": offset,
            "has_more": offset + len(items) < total, "note": "Tool results are summarized to keep the UI responsive."}


@app.get("/api/tasks/{tid}/operations/{operation_id}")
def task_operation_detail(tid: str, operation_id: str):
    """Return bounded, redacted details for one operation belonging to this task."""
    task = db.get_task(tid)
    if not task:
        raise HTTPException(404, "Task not found")
    operation = db.get_tool_operation(operation_id)
    if not operation or operation.get("task_id") != tid:
        raise HTTPException(404, "Operation not found")

    def parse_bounded(raw, limit=12_000):
        if not raw:
            return None
        raw = str(raw)
        if len(raw) > 100_000:
            return {"truncated": True, "preview": raw[:limit], "serialized_chars": len(raw)}
        try:
            value = json.loads(raw)
        except (TypeError, json.JSONDecodeError):
            value = {"unavailable": "Не удалось разобрать сохранённые данные"}

        value = db._redact_trace_value(value)

        def bound(item, depth=0):
            if depth > 8:
                return "[достигнута глубина отображения]"
            if isinstance(item, str):
                return item[:limit] + ("… [сокращено]" if len(item) > limit else "")
            if isinstance(item, dict):
                result = {}
                for index, (key, child) in enumerate(item.items()):
                    if index >= 100:
                        result["_truncated"] = "Скрыты дополнительные поля"
                        break
                    result[str(key)[:120]] = bound(child, depth + 1)
                return result
            if isinstance(item, list):
                return [bound(child, depth + 1) for child in item[:100]] + (
                    [{"_truncated": f"Скрыто элементов: {len(item) - 100}"}] if len(item) > 100 else []
                )
            return item
        return bound(value)

    try:
        checkpoint = json.loads(task.get("checkpoint_json") or "{}")
    except (TypeError, json.JSONDecodeError):
        checkpoint = {}
    if not isinstance(checkpoint, dict):
        checkpoint = {}
    recovered_result = _checkpoint_tool_receipt(checkpoint, operation)
    status, detail = _operation_status(operation, checkpoint)
    result_value = parse_bounded(operation.get("result_json"))
    if result_value is None and recovered_result is not None:
        result_value = parse_bounded(json.dumps(recovered_result, ensure_ascii=False))
    elif isinstance(result_value, dict) and isinstance(recovered_result, dict):
        # A completed journal summary may be intentionally compact. Merge the
        # checkpoint transcript/archive back into it without replacing final state.
        for key in ("_terminal_text", "_terminal_output", "_terminal_command", "result_id"):
            if key not in result_value and key in recovered_result:
                result_value[key] = parse_bounded(json.dumps(recovered_result[key], ensure_ascii=False))
    return {
        "operation_id": operation_id,
        "task_id": tid,
        "tool_name": str(operation.get("tool_name") or "Инструмент")[:120],
        "status": status,
        "status_detail": detail[:500],
        "created_at": operation.get("created_at"),
        "updated_at": operation.get("updated_at"),
        "arguments": parse_bounded(operation.get("arguments_json")),
        "result": result_value,
    }


@app.get("/api/projects")
def projects():
    return db.list_projects()


@app.post("/api/projects")
def create_project(payload: ProjectCreate):
    from . import project_knowledge
    import uuid

    name = " ".join(payload.name.split()).strip()
    if not name:
        raise HTTPException(400, "Название проекта не может быть пустым")
    project_id = str(uuid.uuid4())
    directory = _workspace_directory_name(name, project_id, fallback="project")
    host_root = Path(settings.workspace_path) / "work" / "projects" / directory
    container_root = f"/host-workspace/projects/{directory}"
    try:
        host_root.mkdir(parents=True, exist_ok=False)
        project = db.create_project(name=name, root_path=str(host_root), container_root=container_root, project_id=project_id)
        project_knowledge.initialize(host_root)
        return project
    except FileExistsError as exc:
        raise HTTPException(409, "Каталог проекта уже существует; повторите создание") from exc
    except Exception as exc:
        raise HTTPException(500, f"Не удалось создать проект: {exc}") from exc

@app.post("/api/projects/cleanup")
def cleanup_projects(payload: ProjectCleanupRequest):
    # First call is always a dry run. Deletion requires explicit confirm=true.
    try:
        return db.cleanup_orphaned_project_directories(
            older_than_days=payload.older_than_days,
            dry_run=not payload.confirm,
        )
    except (OSError, ValueError) as exc:
        raise HTTPException(400, str(exc)) from exc


@app.get("/api/tasks")
def tasks(conversation_id: str | None = None):
    result = []
    for task in db.list_tasks(conversation_id):
        item = dict(task)
        try:
            checkpoint = json.loads(item.get("checkpoint_json") or "{}")
        except (TypeError, json.JSONDecodeError):
            checkpoint = {}
        if not isinstance(checkpoint, dict):
            checkpoint = {}
        item["activity"] = checkpoint.get("activity") or _fallback_activity(item)
        project = db.get_project(str(item.get("project_id"))) if item.get("project_id") else None
        item["project_name"] = project.get("name") if project else None
        item["reasoning"] = bool(checkpoint.get("reasoning", True))
        clarification = checkpoint.get("clarification")
        item["awaiting_clarification"] = bool(
            checkpoint.get("pause_reason") == "needs_user_input"
            and isinstance(clarification, dict)
            and not clarification.get("resolved")
        )
        if item["awaiting_clarification"]:
            item["clarification_question"] = str(
                clarification.get("question") or checkpoint.get("pending_question") or ""
            )[:1000]
        item.pop("attachments_json", None)
        item.pop("attachments", None)
        if item.get("status") == "paused":
            item["pause_report"] = _pause_report(item, checkpoint)
        # A checkpoint can contain a large transcript archive; the UI needs
        # only status/activity, not the serialized recovery state.
        item.pop("checkpoint_json", None)
        result.append(item)
    return result

def task_action(tid: str, action):
    try:
        result = action(tid)
        if isinstance(result, dict):
            result = dict(result)
            result.pop("attachments_json", None)
            result.pop("attachments", None)
        return result
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.get("/api/tasks/{tid}/usage")
def task_usage(tid: str):
    task = db.get_task(tid)
    if not task:
        raise HTTPException(404, "Task not found")
    usage = db.get_model_usage(tid)
    try:
        checkpoint = json.loads(task.get("checkpoint_json") or "{}")
    except Exception:
        checkpoint = {}
    provider = str(checkpoint.get("provider") or "ollama") if isinstance(checkpoint, dict) else "ollama"
    fallback_context = settings.llama_cpp_context if provider == "llama_cpp" else settings.ollama_context_fallback
    has_context_profile = bool(checkpoint.get("model_context_source")) if isinstance(checkpoint, dict) else False
    saved_context = checkpoint.get("model_num_ctx") if isinstance(checkpoint, dict) else None
    context_limit = int(saved_context if saved_context and has_context_profile else fallback_context)
    usage["context_limit"] = context_limit
    usage["model_context_length"] = checkpoint.get("model_context_length") if isinstance(checkpoint, dict) else None
    usage["context_source"] = checkpoint.get("model_context_source") if isinstance(checkpoint, dict) else None
    usage["context_confirmed"] = bool(checkpoint.get("model_context_confirmed", False)) if isinstance(checkpoint, dict) else False
    usage["model"] = checkpoint.get("model") if isinstance(checkpoint, dict) else None
    usage["current_context_percent"] = round(100 * usage["current_prompt_tokens"] / context_limit, 1) if context_limit else 0
    usage["max_context_percent"] = round(100 * usage["max_prompt_tokens"] / context_limit, 1) if context_limit else 0
    return usage

@app.post("/api/tasks/{tid}/pause")
def pause_task(tid: str):
    return task_action(tid, agent.pause)

@app.post("/api/tasks/{tid}/resume")
def resume_task(tid: str):
    return task_action(tid, agent.resume)

@app.post("/api/tasks/{tid}/cancel")
def cancel_task(tid: str):
    return task_action(tid, agent.cancel)


@app.get("/api/settings/context-compaction")
def get_context_compaction_settings():
    stored = db.get_app_setting("context_compaction_threshold")
    try:
        threshold = int(stored) if stored is not None else 80
    except (TypeError, ValueError):
        threshold = 80
    return {"threshold_percent": min(95, max(50, threshold))}


@app.put("/api/settings/context-compaction")
def update_context_compaction_settings(payload: ContextCompactionSettings):
    db.set_app_setting("context_compaction_threshold", str(payload.threshold_percent))
    return {"threshold_percent": payload.threshold_percent}


@app.get("/api/settings/debug-trace")
def get_debug_trace_settings():
    def resolve(key, env_default):
        stored = db.get_app_setting(key)
        if stored is None:
            return bool(env_default), "env"
        return str(stored).lower() in {"1", "true", "yes", "on"}, "ui"
    enabled, source = resolve("debug_llm_trace", settings.debug_llm_trace)
    thinking, thinking_source = resolve("debug_llm_thinking", settings.debug_llm_thinking)
    return {"enabled": enabled, "thinking": thinking, "source": source,
            "thinking_source": thinking_source}


@app.put("/api/settings/debug-trace")
def update_debug_trace_settings(payload: DebugTraceSettings):
    # UI overrides environment defaults; trace data remains disabled by default.
    db.set_app_setting("debug_llm_trace", "true" if payload.enabled else "false")
    db.set_app_setting("debug_llm_thinking", "true" if payload.enabled and payload.thinking else "false")
    return {"enabled": payload.enabled, "thinking": bool(payload.enabled and payload.thinking), "source": "ui"}


@app.get("/api/tasks/{tid}/trace")
def export_task_trace(tid: str):
    if not db.get_task(tid):
        raise HTTPException(404, "Task not found")
    return {"task_id": tid, "events": db.list_debug_trace(tid, limit=2000)}


@app.get("/api/sandbox/proxy-status")
def sandbox_proxy_status():
    """Return the last shared-proxy lifecycle check without exposing credentials."""
    return sandbox_manager.proxy_status()


@app.get("/api/llm/provider")
def get_llm_provider():
    from .core import client, active_llm_provider
    try:
        client.models()
        status = client.status()
        if active_llm_provider == "ollama":
            status = {"provider": "ollama", "available": True, "runtime": status}
    except Exception as exc:
        status = {"provider": active_llm_provider, "available": False, "error": str(exc)}
    return {
        "provider": active_llm_provider,
        "providers": [
            {"id": "ollama", "name": "Ollama"},
            {"id": "llama_cpp", "name": "llama.cpp"},
        ],
        "status": status,
    }


@app.post("/api/llm/provider")
def select_llm_provider(payload: ProviderSelect):
    from .core import active_llm_provider, switch_llm_provider
    # A live worker must never have its backend replaced mid-request. Paused and
    # interrupted tasks are durable checkpoints and may safely coexist with a
    # different active provider because their original provider is pinned below.
    blocking = {"queued", "running", "cancelling"}
    all_tasks = db.list_all_tasks()

    # A cancellation can outlive its worker (for example, if the process exits
    # after accepting the request). Reconcile orphaned "cancelling" records
    # against the persistent terminal runtime before deciding whether they
    # still block a provider switch. Never clear the state without confirmation.
    for task in all_tasks:
        if task.get("status") != "cancelling":
            continue
        worker = agent.threads.get(task.get("id"))
        if worker is not None and worker.is_alive():
            continue
        conversation_id = task.get("conversation_id")
        try:
            outcome = (
                sandbox_manager.interrupt_operation(conversation_id)
                if conversation_id else {"state": "idle"}
            )
        except Exception:
            outcome = {"state": "unknown"}
        if outcome.get("state") in {"interrupted", "completed", "timed_out", "failed", "idle"}:
            db.update_task(
                task["id"], status="cancelled", error="Cancelled by user"
            )
            task["status"] = "cancelled"

    blocking_tasks = [
        task for task in all_tasks if task.get("status") in blocking
    ]
    if blocking_tasks:
        details = ", ".join(
            f"{task.get('id', '?')} ({task.get('status')})"
            for task in blocking_tasks[:10]
        )
        suffix = f" Блокирующие задачи: {details}."
        if len(blocking_tasks) > 10:
            suffix += f" И ещё {len(blocking_tasks) - 10}."
        raise HTTPException(
            409,
            "Нельзя переключить LLM-сервер, пока есть выполняющиеся или ожидающие запуска задачи. "
            "Дождись их завершения или отмени их и повтори переключение." + suffix,
        )

    try:
        result = switch_llm_provider(payload.provider)
        return {**result, "status": get_llm_provider()["status"]}
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:
        raise HTTPException(503, str(exc)) from exc


@app.get("/api/ollama/model-profile")
def ollama_model_profile():
    from .core import client, active_llm_provider
    key = "selected_llama_cpp_model" if active_llm_provider == "llama_cpp" else "selected_ollama_model"
    fallback_model = settings.llama_cpp_model if active_llm_provider == "llama_cpp" else settings.model
    model = db.get_app_setting(key, fallback_model)
    if active_llm_provider == "llama_cpp":
        model = client.models().get("selected_model") or model
    try:
        return client.model_profile(model)
    except Exception as exc:
        raise HTTPException(503, str(exc)) from exc

@app.get("/api/ollama/generation")
def ollama_generation():
    from .core import client
    return dict(getattr(client, "last_generation_stats", {}))


@app.get("/api/ollama/status")
def ollama_status():
    from .core import client
    try:
        return client.status()
    except Exception as exc:
        raise HTTPException(503, str(exc)) from exc

@app.get("/api/ollama/models")
def ollama_models():
    from .core import client
    try:
        return client.models()
    except Exception as exc:
        raise HTTPException(503, str(exc)) from exc

@app.get("/api/settings/agent-models")
def get_agent_model_settings():
    from .core import client, active_llm_provider
    try:
        catalog = client.models()
    except Exception as exc:
        raise HTTPException(503, str(exc)) from exc
    models = catalog.get("models", []) if isinstance(catalog, dict) else []
    available = {
        str(item.get("name")) for item in models
        if isinstance(item, dict) and item.get("name")
    }
    active_model = str(catalog.get("selected_model") or "") if isinstance(catalog, dict) else ""
    planner_default = "bonsai2.5-27b"
    executor_default = "qwen3.5:9b"
    if available:
        if planner_default not in available:
            planner_default = active_model if active_model in available else sorted(available)[0]
        if executor_default not in available:
            executor_default = active_model if active_model in available else sorted(available)[0]
    planner_key = f"planner_model_{active_llm_provider}"
    executor_key = f"executor_model_{active_llm_provider}"
    summary_key = f"context_summary_model_{active_llm_provider}"
    planner_model = db.get_app_setting(planner_key, planner_default)
    executor_model = db.get_app_setting(executor_key, executor_default)
    summary_default = executor_model or executor_default
    summary_model = db.get_app_setting(summary_key, summary_default)
    if available and planner_model not in available:
        planner_model = planner_default
    if available and executor_model not in available:
        executor_model = executor_default
    if available and summary_model not in available:
        summary_model = summary_default if summary_default in available else executor_default
    return {
        "provider": active_llm_provider,
        "models": models,
        "planner_model": planner_model,
        "executor_model": executor_model,
        "summary_model": summary_model,
        "defaults": {"planner_model": planner_default, "executor_model": executor_default,
                     "summary_model": summary_default},
    }


@app.put("/api/settings/agent-models")
def update_agent_model_settings(payload: AgentModelsSelect):
    from .core import client, active_llm_provider
    try:
        catalog = client.models()
    except Exception as exc:
        raise HTTPException(503, str(exc)) from exc
    available = {
        str(item.get("name")) for item in catalog.get("models", [])
        if isinstance(item, dict) and item.get("name")
    } if isinstance(catalog, dict) else set()
    if payload.planner_model not in available:
        raise HTTPException(400, f"Модель планировщика {payload.planner_model!r} недоступна у текущего провайдера")
    if payload.executor_model not in available:
        raise HTTPException(400, f"Модель исполнителя {payload.executor_model!r} недоступна у текущего провайдера")
    summary_model = payload.summary_model or payload.executor_model
    if summary_model not in available:
        raise HTTPException(400, f"Модель суммаризации {summary_model!r} недоступна у текущего провайдера")
    db.set_app_setting(f"planner_model_{active_llm_provider}", payload.planner_model)
    db.set_app_setting(f"executor_model_{active_llm_provider}", payload.executor_model)
    db.set_app_setting(f"context_summary_model_{active_llm_provider}", summary_model)
    return {
        "provider": active_llm_provider,
        "planner_model": payload.planner_model,
        "executor_model": payload.executor_model,
        "summary_model": summary_model,
    }


@app.post("/api/ollama/model")
def ollama_select_model(payload: ModelSelect):
    from .core import client
    try:
        return client.select_model(payload.model)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:
        raise HTTPException(503, str(exc)) from exc

@app.post("/api/ollama/unload")
def ollama_unload():
    from .core import client
    try:
        return client.unload()
    except Exception as exc:
        raise HTTPException(503, str(exc)) from exc

def main():
    # Deliberately bind to localhost by default. Do not expose to LAN without auth.
    uvicorn.run("agent.web:app", host=settings.host, port=settings.port, reload=False)

if __name__ == "__main__":
    main()
