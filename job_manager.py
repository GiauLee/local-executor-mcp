"""SQLite-backed Async Multi-Agent Job Manager (WAL mode, zero external dependencies)."""

from __future__ import annotations

import json
import os
import queue
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from agent_loop import check_resources_or_busy_payload, load_context_files, run_react_turn
from llm_client import LLMClient
from model_profiles import resolve_model
from roles import get_role
from security import validate_workdir
from worktree import create_worktree, remove_worktree

TERMINAL_STATUSES = {
    "completed",
    "needs_clarification",
    "max_steps_reached",
    "failed",
    "cancelled",
    "hpc_busy_fallback_to_lead",
}


def _default_db_path() -> Path:
    raw = os.environ.get("LOCAL_EXECUTOR_DB_PATH")
    if raw:
        return Path(raw).expanduser()
    return Path.home() / ".cache" / "local-executor-mcp" / "jobs.db"


class AsyncJobManager:
    """Manages persistent multi-agent jobs with background workers and SQLite WAL state."""

    def __init__(
        self,
        client: LLMClient | None = None,
        db_path: Path | str | None = None,
        default_model: str | None = None,
        concurrency: int | None = None,
    ) -> None:
        self.client = client or LLMClient()
        self.db_path = Path(db_path).expanduser() if db_path else _default_db_path()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.default_model = default_model or resolve_model(None)
        self._explicit_default = bool(default_model)
        self.concurrency = max(
            1, concurrency or int(os.environ.get("LOCAL_EXECUTOR_CONCURRENCY", "1"))
        )

        self._db_lock = threading.Lock()
        self._work_queue: queue.Queue[str | None] = queue.Queue()
        self._cancel_flags: dict[str, threading.Event] = {}
        self._job_events: dict[str, threading.Event] = {}
        self._shutdown = threading.Event()
        self._init_db()

        self._workers: list[threading.Thread] = []
        for idx in range(self.concurrency):
            t = threading.Thread(
                target=self._worker_loop,
                name=f"executor-worker-{idx + 1}",
                daemon=True,
            )
            t.start()
            self._workers.append(t)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    def _init_db(self) -> None:
        with self._db_lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    job_id TEXT PRIMARY KEY,
                    role TEXT NOT NULL,
                    status TEXT NOT NULL,
                    model TEXT NOT NULL,
                    workdir TEXT NOT NULL,
                    effective_workdir TEXT NOT NULL,
                    repo_root TEXT,
                    worktree_path TEXT,
                    worktree_branch TEXT,
                    allow_write INTEGER NOT NULL,
                    allow_shell INTEGER NOT NULL,
                    max_steps INTEGER NOT NULL,
                    task TEXT NOT NULL,
                    messages_json TEXT NOT NULL,
                    progress_json TEXT NOT NULL,
                    result_json TEXT,
                    error_text TEXT,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                )
                """
            )
            conn.commit()

    def shutdown(self) -> None:
        self._shutdown.set()
        for _ in self._workers:
            self._work_queue.put(None)

    def queue_stats(self) -> dict[str, int]:
        with self._db_lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT status, COUNT(*) AS cnt FROM jobs WHERE status IN ('queued', 'running') GROUP BY status"
            ).fetchall()
        counts = {"queued": 0, "running": 0, "concurrency": self.concurrency}
        for r in rows:
            counts[str(r["status"])] = int(r["cnt"])
        return counts

    def submit_task(
        self,
        task: str,
        workdir: str,
        role: str = "developer",
        use_worktree: bool = False,
        context_files: list[str] | None = None,
        max_steps: int | None = None,
        allow_shell: bool | None = None,
        model: str | None = None,
    ) -> dict[str, Any]:
        root = validate_workdir(workdir)
        role_spec = get_role(role)
        chosen_model = model or (self.default_model if self._explicit_default else resolve_model(role_spec.name))
        job_id = f"{role_spec.name[:3]}-{uuid.uuid4().hex[:8]}"

        # Fail-Fast HPC Resource Check before creating worktrees or queueing
        busy = check_resources_or_busy_payload(
            self.client, job_id, chosen_model, root, role=role_spec.name
        )
        if busy is not None:
            return {"job_id": job_id, **busy}

        eff_write = role_spec.allow_write
        eff_shell = role_spec.allow_shell if allow_shell is None else (role_spec.allow_shell and allow_shell)
        step_limit = max_steps or role_spec.default_max_steps

        repo_root: str | None = None
        wt_path: str | None = None
        wt_branch: str | None = None
        effective_dir = root

        if use_worktree and eff_write:
            wt = create_worktree(root, job_id)
            repo_root = str(wt.repo_root)
            wt_path = str(wt.worktree_path)
            wt_branch = wt.branch_name
            effective_dir = wt.effective_workdir

        context_blob = load_context_files(effective_dir, context_files)
        user_msg = f"Workspace: {effective_dir}\nRole: {role_spec.name}\n\nTask from Tech Lead:\n{task}"
        if context_blob:
            user_msg += f"\n\nPreloaded context files:\n{context_blob}"

        messages = [
            {"role": "system", "content": role_spec.system_prompt},
            {"role": "user", "content": user_msg},
        ]
        now = time.time()
        progress = {"current_step": 0, "max_steps": step_limit, "phase": "queued"}

        with self._db_lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO jobs (
                    job_id, role, status, model, workdir, effective_workdir,
                    repo_root, worktree_path, worktree_branch,
                    allow_write, allow_shell, max_steps, task,
                    messages_json, progress_json, result_json, error_text,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, ?, ?)
                """,
                (
                    job_id,
                    role_spec.name,
                    "queued",
                    chosen_model,
                    str(root),
                    str(effective_dir),
                    repo_root,
                    wt_path,
                    wt_branch,
                    int(eff_write),
                    int(eff_shell),
                    step_limit,
                    task,
                    json.dumps(messages, ensure_ascii=False),
                    json.dumps(progress, ensure_ascii=False),
                    now,
                    now,
                ),
            )
            conn.commit()

        self._cancel_flags[job_id] = threading.Event()
        self._job_events[job_id] = threading.Event()
        self._work_queue.put(job_id)

        return {
            "job_id": job_id,
            "role": role_spec.name,
            "status": "queued",
            "model": chosen_model,
            "workdir": str(root),
            "effective_workdir": str(effective_dir),
            "worktree_branch": wt_branch,
            "queue": self.queue_stats(),
            "next_step": f"Job queued asynchronously. Call get_task_status(job_id='{job_id}') to monitor progress or fetch results.",
        }

    def reply_task(
        self,
        job_id: str,
        message: str,
        max_steps: int | None = None,
        allow_shell: bool | None = None,
    ) -> dict[str, Any]:
        with self._db_lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            if row is None:
                raise KeyError(f"Unknown job_id '{job_id}'.")
            if row["status"] in ("queued", "running"):
                raise RuntimeError(f"Job '{job_id}' is currently {row['status']}. Wait or cancel before replying.")

            busy = check_resources_or_busy_payload(
                self.client,
                job_id,
                row["model"],
                Path(row["effective_workdir"]),
                role=row["role"],
            )
            if busy is not None:
                return {"job_id": job_id, **busy}

            messages = json.loads(row["messages_json"])
            messages.append({"role": "user", "content": f"Tech Lead follow-up:\n{message}"})
            step_limit = max_steps or int(row["max_steps"])
            eff_shell = int(row["allow_shell"]) if allow_shell is None else int(bool(allow_shell))
            now = time.time()
            progress = {"current_step": 0, "max_steps": step_limit, "phase": "queued_reply"}

            conn.execute(
                """
                UPDATE jobs
                SET status = 'queued',
                    allow_shell = ?,
                    max_steps = ?,
                    messages_json = ?,
                    progress_json = ?,
                    error_text = NULL,
                    updated_at = ?
                WHERE job_id = ?
                """,
                (
                    eff_shell,
                    step_limit,
                    json.dumps(messages, ensure_ascii=False),
                    json.dumps(progress, ensure_ascii=False),
                    now,
                    job_id,
                ),
            )
            conn.commit()

        self._cancel_flags[job_id] = threading.Event()
        self._job_events[job_id] = threading.Event()
        self._work_queue.put(job_id)

        return {
            "job_id": job_id,
            "role": row["role"],
            "status": "queued",
            "effective_workdir": row["effective_workdir"],
            "worktree_branch": row["worktree_branch"],
            "next_step": f"Follow-up queued on existing session. Call get_task_status(job_id='{job_id}').",
        }

    def get_task_status(self, job_id: str, wait_sec: int = 0) -> dict[str, Any]:
        bounded_wait = max(0, min(int(wait_sec), 30))
        if bounded_wait > 0:
            ev = self._job_events.get(job_id)
            if ev is not None:
                ev.wait(timeout=bounded_wait)

        with self._db_lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
        if row is None:
            raise KeyError(f"Unknown job_id '{job_id}'.")

        payload: dict[str, Any] = {
            "job_id": row["job_id"],
            "role": row["role"],
            "status": row["status"],
            "model": row["model"],
            "workdir": row["workdir"],
            "effective_workdir": row["effective_workdir"],
            "worktree_path": row["worktree_path"],
            "worktree_branch": row["worktree_branch"],
            "progress": json.loads(row["progress_json"]),
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }
        if row["error_text"]:
            payload["error"] = row["error_text"]
        if row["result_json"]:
            payload["result"] = json.loads(row["result_json"])
        return payload

    def cancel_task(self, job_id: str, cleanup_worktree: bool = False) -> dict[str, Any]:
        flag = self._cancel_flags.get(job_id)
        if flag is not None:
            flag.set()

        cleanup_info: dict[str, Any] | None = None
        with self._db_lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            if row is None:
                raise KeyError(f"Unknown job_id '{job_id}'.")
            if row["status"] == "queued":
                conn.execute(
                    "UPDATE jobs SET status = 'cancelled', updated_at = ? WHERE job_id = ?",
                    (time.time(), job_id),
                )
                conn.commit()
                ev = self._job_events.get(job_id)
                if ev:
                    ev.set()

            if cleanup_worktree and row["worktree_path"] and row["repo_root"]:
                cleanup_info = remove_worktree(
                    Path(row["repo_root"]),
                    Path(row["worktree_path"]),
                    row["worktree_branch"],
                )

        return {
            "job_id": job_id,
            "cancel_requested": True,
            "cleanup_worktree": cleanup_info,
        }

    def list_tasks(self, status: str | None = None, limit: int = 20) -> dict[str, Any]:
        bounded = max(1, min(int(limit), 100))
        with self._db_lock, self._connect() as conn:
            if status:
                rows = conn.execute(
                    "SELECT job_id, role, status, model, effective_workdir, worktree_branch, progress_json, updated_at FROM jobs WHERE status = ? ORDER BY updated_at DESC LIMIT ?",
                    (status, bounded),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT job_id, role, status, model, effective_workdir, worktree_branch, progress_json, updated_at FROM jobs ORDER BY updated_at DESC LIMIT ?",
                    (bounded,),
                ).fetchall()
        return {
            "queue": self.queue_stats(),
            "tasks": [
                {
                    "job_id": r["job_id"],
                    "role": r["role"],
                    "status": r["status"],
                    "model": r["model"],
                    "effective_workdir": r["effective_workdir"],
                    "worktree_branch": r["worktree_branch"],
                    "progress": json.loads(r["progress_json"]),
                    "updated_at": r["updated_at"],
                }
                for r in rows
            ],
        }

    def _update_progress(self, job_id: str, progress: dict[str, Any]) -> None:
        with self._db_lock, self._connect() as conn:
            conn.execute(
                "UPDATE jobs SET progress_json = ?, updated_at = ? WHERE job_id = ?",
                (json.dumps(progress, ensure_ascii=False), time.time(), job_id),
            )
            conn.commit()

    def _worker_loop(self) -> None:
        while not self._shutdown.is_set():
            job_id = self._work_queue.get()
            if job_id is None:
                break
            try:
                self._run_single_job(job_id)
            finally:
                ev = self._job_events.get(job_id)
                if ev is not None:
                    ev.set()
                self._work_queue.task_done()

    def _run_single_job(self, job_id: str) -> None:
        with self._db_lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            if row is None or row["status"] == "cancelled":
                return
            conn.execute(
                "UPDATE jobs SET status = 'running', updated_at = ? WHERE job_id = ?",
                (time.time(), job_id),
            )
            conn.commit()

        cancel_ev = self._cancel_flags.get(job_id)
        messages = json.loads(row["messages_json"])

        try:
            result = run_react_turn(
                client=self.client,
                session_id=job_id,
                role=row["role"],
                model=row["model"],
                workdir=Path(row["effective_workdir"]),
                allow_write=bool(row["allow_write"]),
                allow_shell=bool(row["allow_shell"]),
                messages=messages,
                max_steps=int(row["max_steps"]),
                progress_cb=lambda prog: self._update_progress(job_id, prog),
                cancel_check=(lambda: bool(cancel_ev and cancel_ev.is_set())),
            )
            if row["worktree_branch"]:
                result["worktree_branch"] = row["worktree_branch"]
                result["worktree_path"] = row["worktree_path"]

            final_status = result.get("status", "completed")
            with self._db_lock, self._connect() as conn:
                conn.execute(
                    """
                    UPDATE jobs
                    SET status = ?,
                        messages_json = ?,
                        result_json = ?,
                        progress_json = ?,
                        updated_at = ?
                    WHERE job_id = ?
                    """,
                    (
                        final_status,
                        json.dumps(messages, ensure_ascii=False),
                        json.dumps(result, ensure_ascii=False),
                        json.dumps(
                            {
                                "phase": final_status,
                                "steps_used": result.get("metrics", {}).get("steps_used", 0),
                                "elapsed_sec": result.get("metrics", {}).get("elapsed_sec", 0),
                                "files_changed": result.get("files_changed", []),
                            },
                            ensure_ascii=False,
                        ),
                        time.time(),
                        job_id,
                    ),
                )
                conn.commit()
        except Exception as exc:  # noqa: BLE001
            with self._db_lock, self._connect() as conn:
                conn.execute(
                    """
                    UPDATE jobs
                    SET status = 'failed',
                        error_text = ?,
                        progress_json = ?,
                        updated_at = ?
                    WHERE job_id = ?
                    """,
                    (
                        f"{type(exc).__name__}: {exc}",
                        json.dumps({"phase": "failed", "error": str(exc)}, ensure_ascii=False),
                        time.time(),
                        job_id,
                    ),
                )
                conn.commit()
