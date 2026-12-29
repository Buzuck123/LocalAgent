import json
import hashlib
import sqlite3
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from .config import settings

_lock = threading.RLock()
_debug_setting_cache: dict[str, bool] = {}
_debug_setting_cache_at = 0.0


class _ClosingConnection(sqlite3.Connection):
    """Make `with connect()` close the SQLite handle after commit/rollback."""
    def __exit__(self, exc_type, exc, traceback):
        try:
            return super().__exit__(exc_type, exc, traceback)
        finally:
            self.close()


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")

def connect():
    con = sqlite3.connect(str(settings.database_path), timeout=30, factory=_ClosingConnection)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys=ON")
    con.execute("PRAGMA busy_timeout=30000")
    # Set per-connection durability/performance policy. journal_mode=WAL is
    # established once in init_db; querying/changing it on every connection
    # needlessly contends with active readers and writers.
    con.execute("PRAGMA synchronous=NORMAL")
    con.execute("PRAGMA wal_autocheckpoint=1000")
    return con


def maintain_database(*, force_checkpoint: bool = False, vacuum_threshold: float = 0.50,
                      minimum_size_bytes: int = 32 * 1024 * 1024) -> dict[str, Any]:
    """Bound SQLite/WAL disk growth without touching live application data.

    WAL is checkpointed at startup. VACUUM is only run when the main database
    is both sizeable and mostly free pages; ordinary writes never trigger it.
    """
    path = Path(settings.database_path)
    if not path.exists():
        return {"checkpoint": "skipped", "vacuum": "skipped", "reason": "database_missing"}
    result: dict[str, Any] = {}
    with _lock:
        con = sqlite3.connect(str(path), timeout=30, factory=_ClosingConnection)
        try:
            con.execute("PRAGMA busy_timeout=30000")
            if force_checkpoint:
                row = con.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
                result["checkpoint"] = list(row) if row else "completed"
            page_count = int(con.execute("PRAGMA page_count").fetchone()[0])
            free_pages = int(con.execute("PRAGMA freelist_count").fetchone()[0])
            db_size = path.stat().st_size if path.exists() else 0
            free_ratio = free_pages / max(1, page_count)
            result.update({
                "database_size_bytes": db_size,
                "page_count": page_count,
                "free_pages": free_pages,
                "free_ratio": round(free_ratio, 4),
            })
            if db_size >= minimum_size_bytes and free_ratio >= vacuum_threshold:
                con.execute("VACUUM")
                # VACUUM may itself write into the WAL; truncate once more so
                # startup maintenance does not leave its own large journal.
                row = con.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
                result["post_vacuum_checkpoint"] = list(row) if row else "completed"
                result["vacuum"] = "completed"
                result["database_size_after_bytes"] = path.stat().st_size
            else:
                result["vacuum"] = "not_needed"
            wal_path = Path(str(path) + "-wal")
            result["wal_size_bytes"] = wal_path.stat().st_size if wal_path.exists() else 0
        finally:
            con.close()
    return result

def init_db():
    # WAL is a database-level mode; set it once rather than on every connect().
    with _lock, connect() as con:
        con.execute("PRAGMA journal_mode=WAL")
        con.executescript("""
        CREATE TABLE IF NOT EXISTS conversations (
            id TEXT PRIMARY KEY, title TEXT NOT NULL, created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT, conversation_id TEXT NOT NULL,
            role TEXT NOT NULL, content TEXT NOT NULL, created_at TEXT NOT NULL, attachments_json TEXT,
            event_id TEXT,
            FOREIGN KEY(conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
        );
        CREATE INDEX IF NOT EXISTS idx_messages_conversation ON messages(conversation_id, id);
        CREATE TABLE IF NOT EXISTS projects (
            id TEXT PRIMARY KEY, name TEXT NOT NULL, root_path TEXT NOT NULL UNIQUE, container_root TEXT,
            knowledge_version INTEGER NOT NULL DEFAULT 1, status TEXT NOT NULL DEFAULT 'active',
            created_at TEXT NOT NULL, updated_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_projects_status ON projects(status);
        CREATE TABLE IF NOT EXISTS tasks (
            id TEXT PRIMARY KEY, project_id TEXT, conversation_id TEXT NOT NULL, user_message TEXT NOT NULL, attachments_json TEXT,
            initial_message_event_id TEXT,
            status TEXT NOT NULL, result TEXT, error TEXT, checkpoint_json TEXT,
            created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
            FOREIGN KEY(conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
        );
        CREATE INDEX IF NOT EXISTS idx_tasks_status ON tasks(status);

        CREATE TABLE IF NOT EXISTS tool_operations (
            operation_id TEXT PRIMARY KEY,
            task_id TEXT NOT NULL,
            tool_name TEXT NOT NULL,
            arguments_json TEXT,
            status TEXT NOT NULL CHECK(status IN ('running', 'completed')),
            result_json TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_tool_operations_task
            ON tool_operations(task_id);

        CREATE TABLE IF NOT EXISTS background_terminal_sessions (
            conversation_id TEXT NOT NULL,
            session_id TEXT NOT NULL,
            runtime_session TEXT NOT NULL,
            operation_id TEXT,
            command TEXT NOT NULL DEFAULT '',
            state TEXT NOT NULL DEFAULT 'starting',
            cursor INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            PRIMARY KEY(conversation_id, session_id),
            FOREIGN KEY(conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
        );
        CREATE INDEX IF NOT EXISTS idx_background_terminal_sessions_conversation
            ON background_terminal_sessions(conversation_id, created_at);
        CREATE TABLE IF NOT EXISTS conversation_sandboxes (
            conversation_id TEXT PRIMARY KEY,
            container_id TEXT NOT NULL UNIQUE,
            container_name TEXT,
            host_port INTEGER NOT NULL,
            auth_token TEXT NOT NULL,
            session_name TEXT NOT NULL DEFAULT 'main',
            status TEXT NOT NULL DEFAULT 'running',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            FOREIGN KEY(conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
        );
        CREATE TABLE IF NOT EXISTS app_settings (
            key TEXT PRIMARY KEY, value TEXT NOT NULL, updated_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS model_requests (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            task_id TEXT,
            model TEXT NOT NULL,
            prompt_eval_count INTEGER,
            eval_count INTEGER,
            prompt_eval_duration_ns INTEGER,
            eval_duration_ns INTEGER,
            created_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_model_requests_task ON model_requests(task_id, id);
        CREATE TABLE IF NOT EXISTS ollama_request_events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            request_id TEXT NOT NULL,
            task_id TEXT,
            model TEXT NOT NULL,
            event_type TEXT NOT NULL,
            phase TEXT,
            elapsed_ms INTEGER,
            error_type TEXT,
            error TEXT,
            details_json TEXT,
            created_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_ollama_events_task ON ollama_request_events(task_id, id);
        CREATE INDEX IF NOT EXISTS idx_ollama_events_request ON ollama_request_events(request_id, id);
        CREATE TABLE IF NOT EXISTS terminal_diagnostics (
            id TEXT PRIMARY KEY, task_id TEXT NOT NULL, conversation_id TEXT NOT NULL,
            terminal_operation_id TEXT NOT NULL, status TEXT NOT NULL,
            messages_json TEXT NOT NULL DEFAULT '[]', actions_json TEXT NOT NULL DEFAULT '[]',
            created_at TEXT NOT NULL, updated_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_terminal_diagnostics_task
            ON terminal_diagnostics(task_id, created_at);
        CREATE INDEX IF NOT EXISTS idx_terminal_diagnostics_operation
            ON terminal_diagnostics(terminal_operation_id);

        CREATE TABLE IF NOT EXISTS debug_trace (
            event_id TEXT PRIMARY KEY,
            task_id TEXT NOT NULL,
            event_type TEXT NOT NULL,
            payload_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY(task_id) REFERENCES tasks(id) ON DELETE CASCADE
        );
        CREATE INDEX IF NOT EXISTS idx_debug_trace_task ON debug_trace(task_id, created_at, event_id);
        """)
        # Add attachment metadata without breaking existing databases.
        message_columns = {row[1] for row in con.execute("PRAGMA table_info(messages)").fetchall()}
        if "attachments_json" not in message_columns:
            con.execute("ALTER TABLE messages ADD COLUMN attachments_json TEXT")
        if "event_id" not in message_columns:
            con.execute("ALTER TABLE messages ADD COLUMN event_id TEXT")
        for row in con.execute("SELECT id FROM messages WHERE event_id IS NULL OR event_id=''").fetchall():
            con.execute("UPDATE messages SET event_id=? WHERE id=?", (uuid.uuid4().hex, row["id"]))
        con.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_messages_event_id ON messages(event_id) WHERE event_id IS NOT NULL")
        task_columns = {row[1] for row in con.execute("PRAGMA table_info(tasks)").fetchall()}
        project_columns = {row[1] for row in con.execute("PRAGMA table_info(projects)").fetchall()}
        if "container_root" not in project_columns:
            con.execute("ALTER TABLE projects ADD COLUMN container_root TEXT")
        if "project_id" not in task_columns:
            con.execute("ALTER TABLE tasks ADD COLUMN project_id TEXT")
        con.execute("CREATE INDEX IF NOT EXISTS idx_tasks_project ON tasks(project_id, created_at)")
        if "attachments_json" not in task_columns:
            con.execute("ALTER TABLE tasks ADD COLUMN attachments_json TEXT")
        if "initial_message_event_id" not in task_columns:
            con.execute("ALTER TABLE tasks ADD COLUMN initial_message_event_id TEXT")
        # Migrate databases created by older releases without requiring data loss.
        tool_columns = {row[1] for row in con.execute("PRAGMA table_info(tool_operations)").fetchall()}
        if "arguments_json" not in tool_columns:
            con.execute("ALTER TABLE tool_operations ADD COLUMN arguments_json TEXT")
        # SQLite cannot add a foreign key with ALTER COLUMN. Rebuild the two
        # journal tables transactionally, preserving all rows. Legacy orphaned
        # task references are retained as NULL (the task no longer exists).
        def has_task_cascade(table: str) -> bool:
            return any(
                row[2] == "tasks" and row[3] == "task_id"
                and row[4] == "id" and str(row[6]).upper() == "CASCADE"
                for row in con.execute(f"PRAGMA foreign_key_list({table})").fetchall()
            )

        if not has_task_cascade("tool_operations"):
            con.execute("""CREATE TABLE tool_operations_new (
                operation_id TEXT PRIMARY KEY, task_id TEXT, tool_name TEXT NOT NULL,
                arguments_json TEXT,
                status TEXT NOT NULL CHECK(status IN ('running', 'completed')),
                result_json TEXT, created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
                FOREIGN KEY(task_id) REFERENCES tasks(id) ON DELETE CASCADE
            )""")
            con.execute("""INSERT INTO tool_operations_new
                (operation_id, task_id, tool_name, arguments_json, status, result_json, created_at, updated_at)
                SELECT operation_id, CASE WHEN EXISTS(SELECT 1 FROM tasks t WHERE t.id=tool_operations.task_id)
                    THEN task_id ELSE NULL END, tool_name, arguments_json, status, result_json, created_at, updated_at
                FROM tool_operations""")
            con.execute("DROP TABLE tool_operations")
            con.execute("ALTER TABLE tool_operations_new RENAME TO tool_operations")
            con.execute("CREATE INDEX IF NOT EXISTS idx_tool_operations_task ON tool_operations(task_id)")

        if not has_task_cascade("model_requests"):
            con.execute("""CREATE TABLE model_requests_new (
                id INTEGER PRIMARY KEY AUTOINCREMENT, task_id TEXT, model TEXT NOT NULL,
                prompt_eval_count INTEGER, eval_count INTEGER,
                prompt_eval_duration_ns INTEGER, eval_duration_ns INTEGER, created_at TEXT NOT NULL,
                FOREIGN KEY(task_id) REFERENCES tasks(id) ON DELETE CASCADE
            )""")
            con.execute("""INSERT INTO model_requests_new
                (id, task_id, model, prompt_eval_count, eval_count, prompt_eval_duration_ns, eval_duration_ns, created_at)
                SELECT id, CASE WHEN task_id IS NOT NULL AND EXISTS(SELECT 1 FROM tasks t WHERE t.id=model_requests.task_id)
                    THEN task_id ELSE NULL END, model, prompt_eval_count, eval_count, prompt_eval_duration_ns, eval_duration_ns, created_at
                FROM model_requests""")
            con.execute("DROP TABLE model_requests")
            con.execute("ALTER TABLE model_requests_new RENAME TO model_requests")
            con.execute("CREATE INDEX IF NOT EXISTS idx_model_requests_task ON model_requests(task_id, id)")

        fk_errors = con.execute("PRAGMA foreign_key_check").fetchall()
        if fk_errors:
            raise sqlite3.IntegrityError(f"Foreign-key migration produced violations: {len(fk_errors)}")

        # A process restart cannot safely resume an in-flight HTTP/tool call.
        # Mark interrupted tasks explicitly so users can inspect/retry them.
        con.execute("UPDATE tasks SET status='interrupted', error='Application restarted while task was running', updated_at=? WHERE status='running'", (now(),))

    # Reclaim abandoned pages from earlier versions and truncate a stale WAL.
    # This is startup-only and guarded by size/free-page thresholds.
    try:
        maintain_database(force_checkpoint=True)
    except sqlite3.OperationalError as exc:
        # Another process may be using the DB during a rolling restart. Normal
        # SQLite auto-checkpointing remains enabled; retry on next startup.
        import logging
        logging.getLogger(__name__).warning("SQLite startup maintenance deferred: %s", exc)

def upsert_background_terminal_session(
    conversation_id: str, session_id: str, runtime_session: str,
    operation_id: str, command: str, state: str, cursor: int = 0,
) -> dict:
    ts = now()
    with _lock, connect() as con:
        con.execute(
            """INSERT INTO background_terminal_sessions
               (conversation_id, session_id, runtime_session, operation_id, command, state, cursor, created_at, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT(conversation_id, session_id) DO UPDATE SET
                 runtime_session=excluded.runtime_session, operation_id=excluded.operation_id,
                 command=excluded.command, state=excluded.state, cursor=excluded.cursor,
                 updated_at=excluded.updated_at""",
            (conversation_id, session_id, runtime_session, operation_id, command, state, int(cursor), ts, ts),
        )
    return get_background_terminal_session(conversation_id, session_id)


def get_background_terminal_session(conversation_id: str, session_id: str) -> dict | None:
    with connect() as con:
        row = con.execute(
            "SELECT * FROM background_terminal_sessions WHERE conversation_id=? AND session_id=?",
            (conversation_id, session_id),
        ).fetchone()
    return dict(row) if row else None


def list_background_terminal_sessions(conversation_id: str) -> list[dict]:
    with connect() as con:
        rows = con.execute(
            "SELECT session_id, state, command, updated_at FROM background_terminal_sessions "
            "WHERE conversation_id=? ORDER BY created_at",
            (conversation_id,),
        ).fetchall()
    return [dict(row) for row in rows]


def update_background_terminal_session(
    conversation_id: str, session_id: str, *, cursor: int | None = None,
    state: str | None = None,
) -> None:
    fields, values = [], []
    if cursor is not None:
        fields.append("cursor=?"); values.append(max(0, int(cursor)))
    if state is not None:
        fields.append("state=?"); values.append(str(state))
    if not fields:
        return
    fields.append("updated_at=?"); values.append(now())
    with _lock, connect() as con:
        con.execute(
            "UPDATE background_terminal_sessions SET " + ", ".join(fields) +
            " WHERE conversation_id=? AND session_id=?",
            (*values, conversation_id, session_id),
        )


def get_sandbox(conversation_id: str) -> dict | None:
    with connect() as con:
        row = con.execute(
            "SELECT * FROM conversation_sandboxes WHERE conversation_id=?",
            (conversation_id,),
        ).fetchone()
        return dict(row) if row else None


def upsert_sandbox(conversation_id: str, container_id: str, container_name: str | None,
                   host_port: int, auth_token: str, session_name: str = "main",
                   status: str = "running") -> None:
    ts = now()
    with _lock, connect() as con:
        con.execute("""INSERT INTO conversation_sandboxes
            (conversation_id, container_id, container_name, host_port, auth_token,
             session_name, status, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(conversation_id) DO UPDATE SET
              container_id=excluded.container_id, container_name=excluded.container_name,
              host_port=excluded.host_port, auth_token=excluded.auth_token,
              session_name=excluded.session_name, status=excluded.status,
              updated_at=excluded.updated_at""",
            (conversation_id, container_id, container_name, host_port, auth_token,
             session_name, status, ts, ts))


def list_sandboxes() -> list[dict]:
    with connect() as con:
        rows = con.execute("SELECT * FROM conversation_sandboxes ORDER BY created_at").fetchall()
        return [dict(row) for row in rows]


def update_sandbox_status(conversation_id: str, status: str) -> None:
    with _lock, connect() as con:
        con.execute("UPDATE conversation_sandboxes SET status=?, updated_at=? WHERE conversation_id=?",
                    (status, now(), conversation_id))


def delete_sandbox(conversation_id: str) -> bool:
    with _lock, connect() as con:
        cur = con.execute("DELETE FROM conversation_sandboxes WHERE conversation_id=?", (conversation_id,))
        return cur.rowcount > 0


def create_conversation(title: str = "Новый диалог") -> dict:
    cid, ts = str(uuid.uuid4()), now()
    with _lock, connect() as con:
        con.execute("INSERT INTO conversations VALUES (?, ?, ?, ?)", (cid, title[:100], ts, ts))
    return get_conversation(cid)

def list_conversations() -> list[dict]:
    with connect() as con:
        rows = con.execute("""SELECT c.*,
          (SELECT content FROM messages m WHERE m.conversation_id=c.id ORDER BY id DESC LIMIT 1) AS last_message
          FROM conversations c ORDER BY updated_at DESC""").fetchall()
        return [dict(r) for r in rows]

def get_conversation(cid: str) -> dict | None:
    with connect() as con:
        row = con.execute("SELECT * FROM conversations WHERE id=?", (cid,)).fetchone()
        return dict(row) if row else None

def rename_conversation(cid: str, title: str):
    with _lock, connect() as con:
        con.execute(
            "UPDATE conversations SET title=?, updated_at=? WHERE id=?",
            (title[:100], now(), cid),
        )

def delete_conversation(cid: str) -> bool:
    with _lock, connect() as con:
        cur = con.execute("DELETE FROM conversations WHERE id=?", (cid,))
        return cur.rowcount > 0

def add_message(cid: str, role: str, content: str, attachments: list[dict] | None = None,
                *, event_id: str | None = None) -> dict:
    ts = now()
    stable_event_id = str(event_id or uuid.uuid4().hex)
    with _lock, connect() as con:
        cur = con.execute(
            "INSERT INTO messages(conversation_id,role,content,created_at,attachments_json,event_id) VALUES (?,?,?,?,?,?)",
            (cid, role, content, ts, json.dumps(attachments or [], ensure_ascii=False), stable_event_id),
        )
        con.execute("UPDATE conversations SET updated_at=? WHERE id=?", (ts, cid))
        item = dict(con.execute("SELECT * FROM messages WHERE id=?", (cur.lastrowid,)).fetchone())
        item["_event_id"] = item.get("event_id")
        return item

def get_messages(cid: str, limit: int = 100) -> list[dict]:
    with connect() as con:
        rows = con.execute("SELECT * FROM (SELECT * FROM messages WHERE conversation_id=? ORDER BY id DESC LIMIT ?) ORDER BY id",
                           (cid, limit)).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            try: item["attachments"] = json.loads(item.pop("attachments_json", "[]") or "[]")
            except (TypeError, json.JSONDecodeError): item["attachments"] = []
            item["_event_id"] = item.get("event_id")
            result.append(item)
        return result

def get_message_by_event_id(cid: str, event_id: str) -> dict | None:
    """Fetch one durable conversation event independently of the history page limit."""
    if not cid or not event_id:
        return None
    with connect() as con:
        row = con.execute(
            "SELECT * FROM messages WHERE conversation_id=? AND event_id=?",
            (cid, event_id),
        ).fetchone()
    if row is None:
        return None
    item = dict(row)
    try:
        item["attachments"] = json.loads(item.pop("attachments_json", "[]") or "[]")
    except (TypeError, json.JSONDecodeError):
        item["attachments"] = []
    item["_event_id"] = item.get("event_id")
    return item


def get_conversation_attachments(cid: str) -> list[dict]:
    """Return all attachment metadata for a conversation, including old messages."""
    result: list[dict] = []
    with connect() as con:
        rows = con.execute(
            "SELECT attachments_json FROM messages WHERE conversation_id=? UNION ALL "
            "SELECT attachments_json FROM tasks WHERE conversation_id=?",
            (cid, cid),
        ).fetchall()
    for row in rows:
        try:
            items = json.loads(row["attachments_json"] or "[]")
        except (TypeError, json.JSONDecodeError):
            continue
        if isinstance(items, list):
            result.extend(item for item in items if isinstance(item, dict))
    return result


def create_task(cid: str, user_message: str, attachments: list[dict] | None = None, *, project_id: str | None = None) -> dict:
    """Create a task and its original user event atomically."""
    tid, ts, event_id = str(uuid.uuid4()), now(), uuid.uuid4().hex
    attachment_json = json.dumps(attachments or [], ensure_ascii=False)
    with _lock, connect() as con:
        if project_id and not con.execute("SELECT 1 FROM projects WHERE id=? AND status='active'", (project_id,)).fetchone():
            raise ValueError(f"Unknown or inactive project id: {project_id}")
        con.execute(
            """INSERT INTO tasks
               (id,project_id,conversation_id,user_message,attachments_json,initial_message_event_id,
                status,created_at,updated_at)
               VALUES(?,?,?,?,?,?,'queued',?,?)""",
            (tid, project_id, cid, user_message, attachment_json, event_id, ts, ts),
        )
        con.execute(
            """INSERT INTO messages
               (conversation_id,role,content,created_at,attachments_json,event_id)
               VALUES(?,?,?,?,?,?)""",
            (cid, "user", user_message, ts, attachment_json, event_id),
        )
        con.execute("UPDATE conversations SET updated_at=? WHERE id=?", (ts, cid))
    return get_task(tid)


def create_project(name: str, root_path: str, project_id: str | None = None, *, container_root: str | None = None) -> dict:
    """Register a durable project shared by multiple independent tasks."""
    pid, ts = str(project_id or uuid.uuid4()), now()
    with _lock, connect() as con:
        con.execute(
            "INSERT INTO projects(id,name,root_path,container_root,knowledge_version,status,created_at,updated_at) "
            "VALUES(?,?,?, ?,1,'active',?,?)",
            (pid, str(name or "LocalAgent Project")[:160], str(root_path), container_root, ts, ts),
        )
    return get_project(pid)


def get_project(project_id: str) -> dict | None:
    with connect() as con:
        row = con.execute("SELECT * FROM projects WHERE id=?", (project_id,)).fetchone()
        return dict(row) if row else None


def list_projects(status: str = "active") -> list[dict]:
    with connect() as con:
        rows = con.execute("SELECT * FROM projects WHERE status=? ORDER BY updated_at DESC", (status,)).fetchall()
        return [dict(row) for row in rows]

def get_task_project(task_id: str) -> dict | None:
    with connect() as con:
        row = con.execute(
            "SELECT p.* FROM projects p JOIN tasks t ON t.project_id=p.id WHERE t.id=?",
            (task_id,),
        ).fetchone()
        return dict(row) if row else None


def list_projects_for_conversation(conversation_id: str, status: str = "active") -> list[dict]:
    """List persistent projects and recent task counts for project-selection UI."""
    with connect() as con:
        rows = con.execute(
            """SELECT p.*, COUNT(t.id) AS task_count,
                      MAX(t.updated_at) AS last_task_at
               FROM projects p LEFT JOIN tasks t ON t.project_id=p.id
               WHERE p.status=?
               GROUP BY p.id ORDER BY p.updated_at DESC""",
            (status,),
        ).fetchall()
        return [dict(row) for row in rows
                if row["task_count"] == 0 or con.execute(
                    "SELECT 1 FROM tasks WHERE project_id=? AND conversation_id=? LIMIT 1",
                    (row["id"], conversation_id),
                ).fetchone()]



def assign_task_project(task_id: str, project_id: str) -> None:
    ts = now()
    with _lock, connect() as con:
        if not con.execute("SELECT 1 FROM projects WHERE id=?", (project_id,)).fetchone():
            raise ValueError(f"Unknown project id: {project_id}")
        con.execute("UPDATE tasks SET project_id=?, updated_at=? WHERE id=?", (project_id, ts, task_id))


def update_project(project_id: str, **fields) -> None:
    allowed = {"name", "root_path", "container_root", "knowledge_version", "status"}
    values = {key: value for key, value in fields.items() if key in allowed}
    values["updated_at"] = now()
    with _lock, connect() as con:
        con.execute("UPDATE projects SET " + ", ".join(f"{key}=?" for key in values) + " WHERE id=?",
                    (*values.values(), project_id))


def update_task(tid: str, **fields):
    allowed = {"status", "result", "error", "checkpoint_json", "initial_message_event_id"}
    values = {k: v for k, v in fields.items() if k in allowed}
    values["updated_at"] = now()
    with _lock, connect() as con:
        con.execute("UPDATE tasks SET " + ", ".join(f"{k}=?" for k in values) + " WHERE id=?",
                    (*values.values(), tid))
    if "status" in values:
        record_debug_trace(tid, "task_status", {"status": values["status"], "error": fields.get("error")})

def get_task(tid: str) -> dict | None:
    with connect() as con:
        row = con.execute("SELECT * FROM tasks WHERE id=?", (tid,)).fetchone()
        if not row: return None
        item = dict(row)
        try: item["attachments"] = json.loads(item.pop("attachments_json", "[]") or "[]")
        except (TypeError, json.JSONDecodeError): item["attachments"] = []
        return item


def accept_task_clarification(tid: str, cid: str, checkpoint_json: str, answer: str,
                              attachments: list[dict] | None = None, *,
                              event_id: str | None = None) -> dict:
    """Atomically persist a clarification answer, checkpoint, and visible chat message."""
    if not answer or not answer.strip():
        raise ValueError("Ответ на уточнение не может быть пустым.")
    ts = now()
    with _lock, connect() as con:
        row = con.execute(
            "SELECT status, checkpoint_json FROM tasks WHERE id=? AND conversation_id=?",
            (tid, cid),
        ).fetchone()
        if row is None:
            raise ValueError("Задача для уточнения не найдена.")
        if row["status"] not in {"paused", "interrupted"}:
            raise ValueError("Задача больше не ожидает уточнения.")
        try:
            old_checkpoint = json.loads(row["checkpoint_json"] or "{}")
        except (TypeError, json.JSONDecodeError):
            old_checkpoint = {}
        old_clarification = old_checkpoint.get("clarification") if isinstance(old_checkpoint, dict) else None
        if not isinstance(old_checkpoint, dict) or old_checkpoint.get("pause_reason") != "needs_user_input" or (
            isinstance(old_clarification, dict) and old_clarification.get("resolved")
        ):
            raise ValueError("Задача больше не ожидает ответа на уточнение.")
        con.execute(
            "UPDATE tasks SET status='queued', checkpoint_json=?, error=NULL, updated_at=? WHERE id=?",
            (checkpoint_json, ts, tid),
        )
        con.execute(
            "INSERT INTO messages(conversation_id,role,content,created_at,attachments_json,event_id) VALUES (?,?,?,?,?,?)",
            (cid, "user", answer.strip(), ts, json.dumps(attachments or [], ensure_ascii=False),
             str(event_id or uuid.uuid4().hex)),
        )
        con.execute("UPDATE conversations SET updated_at=? WHERE id=?", (ts, cid))
    task = get_task(tid)
    if task is None:
        raise RuntimeError("Не удалось прочитать задачу после сохранения уточнения.")
    return task



def _tool_arguments_summary(arguments: dict[str, Any] | None) -> str:
    """Persist useful call parameters without copying large document payloads into the journal."""
    if not isinstance(arguments, dict):
        arguments = {}
    bulky_keys = {"content", "rows", "paragraphs", "tables", "old_text", "new_text", "params", "filters", "aggregations"}
    summary = {}
    for key, value in arguments.items():
        if key in bulky_keys:
            raw = json.dumps(value, ensure_ascii=False, default=str, separators=(",", ":"))
            summary[key] = {
                "omitted_from_journal": True,
                "type": type(value).__name__,
                "serialized_chars": len(raw),
                "sha256": hashlib.sha256(raw.encode("utf-8", errors="replace")).hexdigest(),
            }
        else:
            summary[key] = value
    encoded = json.dumps(summary, ensure_ascii=False, default=str, separators=(",", ":"))
    # Large payloads are represented by deterministic hashes above; operational
    # arguments such as terminal commands remain directly inspectable.
    return encoded


def create_tool_operation(
    operation_id: str,
    task_id: str,
    tool_name: str,
    arguments: dict[str, Any] | None = None,
) -> dict:
    """Register a tool intent and a bounded, useful summary of its arguments before dispatch."""
    if not operation_id or not task_id or not tool_name:
        raise ValueError("operation_id, task_id и tool_name обязательны")

    ts = now()
    arguments_json = _tool_arguments_summary(arguments)
    with _lock, connect() as con:
        con.execute(
            """INSERT INTO tool_operations
               (operation_id, task_id, tool_name, arguments_json, status,
                result_json, created_at, updated_at)
               VALUES (?, ?, ?, ?, 'running', NULL, ?, ?)""",
            (operation_id, task_id, tool_name, arguments_json, ts, ts),
        )

    operation = get_tool_operation(operation_id)
    if operation is None:
        raise RuntimeError("Не удалось прочитать зарегистрированную операцию")
    return operation


def get_tool_operation(operation_id: str) -> dict | None:
    """Получить состояние операции по её уникальному идентификатору."""
    with connect() as con:
        row = con.execute(
            "SELECT * FROM tool_operations WHERE operation_id = ?",
            (operation_id,),
        ).fetchone()
        return dict(row) if row else None


def complete_tool_operation(
    operation_id: str,
    result: dict[str, Any],
) -> dict:
    """Сохранить результат только для зарегистрированной running-операции."""
    if not isinstance(result, dict):
        raise TypeError("result должен быть словарём")

    result_json = json.dumps(
        result,
        ensure_ascii=False,
        separators=(",", ":"),
    )

    with _lock, connect() as con:
        cur = con.execute(
            """UPDATE tool_operations
               SET status = 'completed', result_json = ?, updated_at = ?
               WHERE operation_id = ? AND status = 'running'""",
            (result_json, now(), operation_id),
        )
        if cur.rowcount != 1:
            raise ValueError(
                f"Операция {operation_id!r} не найдена или уже завершена"
            )

    operation = get_tool_operation(operation_id)
    if operation is None:
        raise RuntimeError("Не удалось прочитать завершённую операцию")
    return operation

def save_tool_operation_progress(
    operation_id: str,
    result: dict[str, Any],
) -> dict:
    """Persist an interim terminal receipt without marking the remote command complete."""
    if not isinstance(result, dict):
        raise TypeError("result должен быть словарём")
    result_json = json.dumps(result, ensure_ascii=False, separators=(",", ":"))
    with _lock, connect() as con:
        cur = con.execute(
            """UPDATE tool_operations
               SET result_json = ?, updated_at = ?
               WHERE operation_id = ? AND status = 'running'""",
            (result_json, now(), operation_id),
        )
        if cur.rowcount != 1:
            raise ValueError(f"Операция {operation_id!r} не найдена или уже завершена")
    operation = get_tool_operation(operation_id)
    if operation is None:
        raise RuntimeError("Не удалось прочитать промежуточный результат операции")
    return operation


def acknowledge_tool_operation_checkpointed(operation_id: str, task_id: str) -> bool:
    """Release a journal duplicate only when the task checkpoint contains its receipt.

    The checkpoint is inspected and the journal payload cleared in one SQLite
    transaction. A caller cannot acknowledge an operation merely by supplying
    its ID: the matching tool receipt must already be durably present. Compact
    terminal summaries that close an earlier interactive handoff are retained.
    """
    if not isinstance(operation_id, str) or not operation_id:
        raise ValueError("operation_id is required")
    if not isinstance(task_id, str) or not task_id:
        raise ValueError("task_id is required")
    with _lock, connect() as con:
        operation = con.execute(
            """SELECT tool_name, status, result_json FROM tool_operations
               WHERE operation_id = ? AND task_id = ?""",
            (operation_id, task_id),
        ).fetchone()
        if operation is None or operation["status"] not in {"running", "completed"} or operation["result_json"] is None:
            return False
        if operation["tool_name"] == "terminal" and operation["status"] == "completed":
            try:
                compact_terminal_result = json.loads(operation["result_json"])
            except (TypeError, json.JSONDecodeError):
                compact_terminal_result = None
            if (
                isinstance(compact_terminal_result, dict)
                and compact_terminal_result.get("_terminal_operation_id")
                and "_terminal_text" not in compact_terminal_result
            ):
                # Keep the small final-state summary for earlier input handoffs;
                # the checkpoint carries their transcript, while this summary
                # records when the underlying remote process actually finished.
                return False
        task = con.execute(
            "SELECT checkpoint_json FROM tasks WHERE id = ?",
            (task_id,),
        ).fetchone()
        if task is None:
            return False
        try:
            checkpoint = json.loads(task["checkpoint_json"] or "")
        except (TypeError, json.JSONDecodeError):
            return False
        if not isinstance(checkpoint, dict) or checkpoint.get("version") != 4:
            return False
        current_tool = checkpoint.get("current_tool")
        if isinstance(current_tool, dict) and current_tool.get("operation_id") == operation_id:
            return False

        expected_event_id = f"tool-operation:{operation_id}"
        receipt_found = any(
            isinstance(message, dict)
            and message.get("role") == "tool"
            and message.get("tool_name") == operation["tool_name"]
            and message.get("_event_id") == expected_event_id
            for message in checkpoint.get("messages", [])
        ) if isinstance(checkpoint.get("messages"), list) else False
        if not receipt_found:
            for entry in checkpoint.get("event_archive", []) if isinstance(checkpoint.get("event_archive"), list) else []:
                message = entry.get("message") if isinstance(entry, dict) else None
                if (
                    isinstance(entry, dict) and entry.get("type") == "message"
                    and isinstance(message, dict)
                    and message.get("role") == "tool"
                    and message.get("tool_name") == operation["tool_name"]
                    and message.get("_event_id") == expected_event_id
                ):
                    receipt_found = True
                    break
        if not receipt_found:
            return False

        cur = con.execute(
            """UPDATE tool_operations SET result_json = NULL, updated_at = ?
               WHERE operation_id = ? AND task_id = ?
                 AND status IN ('running', 'completed') AND result_json IS NOT NULL""",
            (now(), operation_id, task_id),
        )
        return cur.rowcount == 1


def acknowledge_checkpointed_tool_operations(task_id: str) -> int:
    """Reconcile the crash window after checkpoint commit but before journal cleanup."""
    if not isinstance(task_id, str) or not task_id:
        raise ValueError("task_id is required")
    with connect() as con:
        rows = con.execute(
            """SELECT operation_id FROM tool_operations
               WHERE task_id = ? AND result_json IS NOT NULL
                 AND (status = 'completed' OR (status = 'running' AND tool_name = 'terminal'))
               ORDER BY created_at, operation_id""",
            (task_id,),
        ).fetchall()
    acknowledged = 0
    for row in rows:
        if acknowledge_tool_operation_checkpointed(row["operation_id"], task_id):
            acknowledged += 1
    return acknowledged


def list_tool_operations(task_id: str, limit: int = 50, offset: int = 0) -> list[dict]:
    """Return a bounded page of durable tool receipts for one task."""
    if not isinstance(task_id, str) or not task_id:
        raise ValueError("task_id is required")
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 200:
        raise ValueError("limit must be between 1 and 200")
    if isinstance(offset, bool) or not isinstance(offset, int) or not 0 <= offset <= 1_000_000:
        raise ValueError("offset must be between 0 and 1000000")
    with connect() as con:
        rows = con.execute(
            "SELECT operation_id, task_id, tool_name, arguments_json, status, result_json, created_at, updated_at "
            "FROM tool_operations WHERE task_id=? ORDER BY created_at DESC, rowid DESC LIMIT ? OFFSET ?",
            (task_id, limit, offset),
        ).fetchall()
        return [dict(row) for row in rows]


def count_tool_operations(task_id: str) -> int:
    with connect() as con:
        row = con.execute("SELECT COUNT(*) FROM tool_operations WHERE task_id=?", (task_id,)).fetchone()
        return int(row[0]) if row else 0


def list_tasks(cid: str | None = None) -> list[dict]:
    with connect() as con:
        if cid:
            rows = con.execute("SELECT * FROM tasks WHERE conversation_id=? ORDER BY created_at DESC", (cid,)).fetchall()
        else:
            rows = con.execute("SELECT * FROM tasks ORDER BY created_at DESC LIMIT 100").fetchall()
        return [dict(r) for r in rows]


def list_all_tasks() -> list[dict]:
    """Return every task; lifecycle decisions must not use the UI's 100-task window."""
    with connect() as con:
        rows = con.execute("SELECT * FROM tasks ORDER BY created_at DESC").fetchall()
        return [dict(r) for r in rows]


def record_model_request(task_id: str | None, model: str, response: dict) -> None:
    """Persist Ollama usage statistics for one completed /api/chat request."""
    if not isinstance(response, dict):
        return
    def nonnegative_int(key):
        value = response.get(key)
        return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None
    if not any(nonnegative_int(key) is not None for key in ("prompt_eval_count", "eval_count")):
        return
    with _lock, connect() as con:
        con.execute(
            "INSERT INTO model_requests(task_id,model,prompt_eval_count,eval_count,prompt_eval_duration_ns,eval_duration_ns,created_at) VALUES (?,?,?,?,?,?,?)",
            (task_id, str(model or ""), nonnegative_int("prompt_eval_count"), nonnegative_int("eval_count"),
             nonnegative_int("prompt_eval_duration"), nonnegative_int("eval_duration"), now()),
        )


def record_ollama_request_event(
    request_id: str,
    task_id: str | None,
    model: str,
    event_type: str,
    *,
    phase: str | None = None,
    elapsed_ms: int | None = None,
    error_type: str | None = None,
    error: str | None = None,
    details: dict | None = None,
) -> None:
    """Persist bounded Ollama request lifecycle events without storing prompts or media."""
    safe_details = _redact_trace_value(details or {})
    with _lock, connect() as con:
        con.execute(
            """INSERT INTO ollama_request_events
               (request_id,task_id,model,event_type,phase,elapsed_ms,error_type,error,details_json,created_at)
               VALUES (?,?,?,?,?,?,?,?,?,?)""",
            (
                str(request_id), task_id, str(model or "")[:200], str(event_type)[:80],
                str(phase)[:80] if phase else None,
                max(0, int(elapsed_ms)) if elapsed_ms is not None else None,
                str(error_type)[:200] if error_type else None,
                str(_redact_trace_value(str(error)))[:2000] if error else None,
                json.dumps(safe_details, ensure_ascii=False, default=str)[:12000],
                now(),
            ),
        )


def list_ollama_request_events(task_id: str, limit: int = 200) -> list[dict]:
    limit = max(1, min(int(limit), 1000))
    with connect() as con:
        rows = con.execute(
            "SELECT * FROM ollama_request_events WHERE task_id=? ORDER BY id LIMIT ?",
            (task_id, limit),
        ).fetchall()
    result = []
    for row in rows:
        item = dict(row)
        try:
            item["details"] = json.loads(item.pop("details_json") or "{}")
        except (TypeError, json.JSONDecodeError):
            item["details"] = {}
        result.append(item)
    return result


def get_model_usage(task_id: str) -> dict:
    with connect() as con:
        rows = con.execute("SELECT * FROM model_requests WHERE task_id=? ORDER BY id", (task_id,)).fetchall()
    items = [dict(row) for row in rows]
    prompts = [r["prompt_eval_count"] for r in items if r["prompt_eval_count"] is not None]
    outputs = [r["eval_count"] for r in items if r["eval_count"] is not None]
    return {
        "requests": len(items), "prompt_tokens_total": sum(prompts), "generated_tokens_total": sum(outputs),
        "current_prompt_tokens": prompts[-1] if prompts else 0, "max_prompt_tokens": max(prompts, default=0),
        "requests_detail": items[-100:],
    }


_TRACE_SECRET_KEYS = {"token", "auth_token", "password", "passwd", "secret", "api_key", "private_key", "authorization", "cookie"}


def _redact_trace_value(value, key: str = ""):
    import re
    if any(marker in key.lower() for marker in _TRACE_SECRET_KEYS):
        return "[REDACTED]"
    if isinstance(value, dict):
        return {str(k): _redact_trace_value(v, str(k)) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_redact_trace_value(item) for item in value]
    if isinstance(value, str):
        value = re.sub(r"(?i)(bearer\s+)[A-Za-z0-9._~+/=-]+", r"\1[REDACTED]", value)
        value = re.sub(r"(?i)(password|passwd|token|secret|api[_-]?key)\s*([=:])\s*[^\s,;]+", r"\1\2[REDACTED]", value)
        return value[:200_000]
    if value is None or isinstance(value, (bool, int, float)):
        return value
    return str(value)[:2000]


def _debug_setting_enabled(key: str, env_default: bool) -> bool:
    global _debug_setting_cache, _debug_setting_cache_at
    now_mono = time.monotonic()
    with _lock:
        if now_mono - _debug_setting_cache_at > 1.0:
            try:
                with connect() as con:
                    rows = con.execute(
                        "SELECT key,value FROM app_settings WHERE key IN ('debug_llm_trace','debug_llm_thinking')"
                    ).fetchall()
                _debug_setting_cache = {
                    str(row["key"]): str(row["value"]).strip().lower() in {"1", "true", "yes", "on"}
                    for row in rows
                }
            except sqlite3.Error:
                _debug_setting_cache = {}
            _debug_setting_cache_at = now_mono
        if key in _debug_setting_cache:
            return _debug_setting_cache[key]
    return bool(env_default)


def record_debug_trace(task_id: str | None, event_type: str, payload: Any, *, thinking: bool = False) -> str | None:
    """Persist an actual trace event only when explicitly enabled; redact secrets."""
    if not task_id or not _debug_setting_enabled("debug_llm_trace", getattr(settings, "debug_llm_trace", False)):
        return None
    if thinking and not _debug_setting_enabled("debug_llm_thinking", getattr(settings, "debug_llm_thinking", False)):
        return None
    event_id = uuid.uuid4().hex
    safe_payload = _redact_trace_value(payload)
    with _lock, connect() as con:
        con.execute(
            "INSERT INTO debug_trace(event_id,task_id,event_type,payload_json,created_at) VALUES (?,?,?,?,?)",
            (event_id, task_id, str(event_type)[:80], json.dumps(safe_payload, ensure_ascii=False, default=str), now()),
        )
    return event_id


def list_debug_trace(task_id: str, limit: int = 500) -> list[dict]:
    limit = max(1, min(int(limit), 2000))
    with connect() as con:
        rows = con.execute(
            "SELECT event_id,event_type,payload_json,created_at FROM debug_trace WHERE task_id=? ORDER BY rowid LIMIT ?",
            (task_id, limit),
        ).fetchall()
    result = []
    for row in rows:
        item = dict(row)
        try:
            item["payload"] = json.loads(item.pop("payload_json"))
        except (TypeError, json.JSONDecodeError):
            item["payload"] = {"unavailable": True}
        result.append(item)
    return result


def get_app_setting(key: str, default=None):
    with connect() as con:
        con.execute("CREATE TABLE IF NOT EXISTS app_settings (key TEXT PRIMARY KEY, value TEXT NOT NULL, updated_at TEXT NOT NULL)")
        row = con.execute("SELECT value FROM app_settings WHERE key=?", (str(key),)).fetchone()
        return row[0] if row else default

def set_app_setting(key: str, value: str):
    global _debug_setting_cache_at
    with _lock, connect() as con:
        con.execute("CREATE TABLE IF NOT EXISTS app_settings (key TEXT PRIMARY KEY, value TEXT NOT NULL, updated_at TEXT NOT NULL)")
        con.execute("INSERT INTO app_settings(key,value,updated_at) VALUES(?,?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at", (str(key), str(value), now()))
    if key in {"debug_llm_trace", "debug_llm_thinking"}:
        _debug_setting_cache_at = 0.0


def delete_app_setting(key: str) -> None:
    global _debug_setting_cache_at
    with _lock, connect() as con:
        con.execute("DELETE FROM app_settings WHERE key=?", (str(key),))
    if key in {"debug_llm_trace", "debug_llm_thinking"}:
        _debug_setting_cache_at = 0.0


def create_terminal_diagnostic(diagnostic_id: str, task_id: str, conversation_id: str,
                               terminal_operation_id: str, messages: list[dict] | None = None) -> dict:
    ts = now()
    with _lock, connect() as con:
        con.execute(
            """INSERT INTO terminal_diagnostics
               (id, task_id, conversation_id, terminal_operation_id, status,
                messages_json, actions_json, created_at, updated_at)
               VALUES (?, ?, ?, ?, 'running', ?, '[]', ?, ?)""",
            (diagnostic_id, task_id, conversation_id, terminal_operation_id,
             json.dumps(messages or [], ensure_ascii=False), ts, ts),
        )
    return get_terminal_diagnostic(diagnostic_id)


def update_terminal_diagnostic(diagnostic_id: str, *, status: str | None = None,
                               messages: list[dict] | None = None,
                               actions: list[dict] | None = None) -> dict:
    fields, values = [], []
    if status is not None:
        fields.append("status=?"); values.append(str(status))
    if messages is not None:
        fields.append("messages_json=?"); values.append(json.dumps(messages, ensure_ascii=False))
    if actions is not None:
        fields.append("actions_json=?"); values.append(json.dumps(actions, ensure_ascii=False))
    fields.append("updated_at=?"); values.append(now())
    with _lock, connect() as con:
        con.execute("UPDATE terminal_diagnostics SET " + ", ".join(fields) + " WHERE id=?",
                    (*values, diagnostic_id))
    return get_terminal_diagnostic(diagnostic_id)


def get_terminal_diagnostic(diagnostic_id: str) -> dict | None:
    with connect() as con:
        row = con.execute("SELECT * FROM terminal_diagnostics WHERE id=?", (diagnostic_id,)).fetchone()
    if row is None:
        return None
    item = dict(row)
    for key in ("messages_json", "actions_json"):
        try:
            item[key.removesuffix("_json")] = json.loads(item[key] or "[]")
        except (TypeError, json.JSONDecodeError):
            item[key.removesuffix("_json")] = []
    return item


def cleanup_orphaned_project_directories(*, older_than_days: int = 30, dry_run: bool = True) -> dict:
    """Remove only old UUID project folders that have no project registry entry.

    Registered projects are retained even when they currently have no tasks.
    The operation is deliberately scoped to workspace/work/projects.
    """
    import os
    import shutil
    from datetime import timedelta

    age_days = max(30, min(int(older_than_days), 3650))
    raw_root = Path(settings.workspace_path) / "work" / "projects"
    if raw_root.is_symlink():
        raise ValueError("Project workspace root must not be a symlink")
    root = raw_root.resolve()
    if not root.exists():
        return {"root": str(root), "dry_run": bool(dry_run), "removed": [], "candidates": [], "skipped": []}
    if not root.is_dir():
        raise ValueError("Project workspace root is not a regular directory")

    with connect() as con:
        registered = {str(row["id"]) for row in con.execute("SELECT id FROM projects").fetchall()}

    cutoff = time.time() - timedelta(days=age_days).total_seconds()
    candidates, removed, skipped = [], [], []
    for entry in root.iterdir():
        if entry.is_symlink() or not entry.is_dir():
            continue
        try:
            project_id = str(uuid.UUID(entry.name))
        except (ValueError, AttributeError):
            continue
        if project_id in registered:
            continue
        try:
            resolved = entry.resolve(strict=True)
            if resolved.parent != root:
                skipped.append({"id": project_id, "reason": "outside_project_root"})
                continue
            newest_mtime = entry.stat().st_mtime
            for current, dirs, files in os.walk(entry, followlinks=False):
                current_path = Path(current)
                newest_mtime = max(newest_mtime, current_path.stat().st_mtime)
                dirs[:] = [name for name in dirs if not (current_path / name).is_symlink()]
                for name in files:
                    item = Path(current) / name
                    if item.is_symlink():
                        continue
                    try:
                        newest_mtime = max(newest_mtime, item.stat().st_mtime)
                    except OSError:
                        pass
            if newest_mtime > cutoff:
                continue
            candidates.append(project_id)
            if not dry_run:
                # Recheck the registry immediately before deletion to avoid
                # racing a project registration that happened after the scan.
                with _lock, connect() as con:
                    if con.execute("SELECT 1 FROM projects WHERE id=?", (project_id,)).fetchone():
                        skipped.append({"id": project_id, "reason": "registered_during_cleanup"})
                        continue
                    shutil.rmtree(entry)
                removed.append(project_id)
        except OSError as exc:
            skipped.append({"id": project_id, "reason": f"{type(exc).__name__}: {exc}"[:300]})
    return {
        "root": str(root), "dry_run": bool(dry_run), "older_than_days": age_days,
        "candidates": candidates, "removed": removed, "skipped": skipped,
    }
