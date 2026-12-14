#!/usr/bin/env python3
"""Stdio MCP Server v2 (Multi-Agent Async Edition) for Claude Code & Gemini Antigravity.

Zero external dependencies (Python 3.10+ stdlib only).
Works identically on Linux HPC and Linux/macOS/Windows personal computers.
"""

from __future__ import annotations

import json
import os
import sys
import traceback
from typing import Any

from agent_loop import ExecutorEngine
from job_manager import AsyncJobManager
from llm_client import LLMClient
from model_profiles import role_model_map
from roles import ROLES

SERVER_INFO = {
    "name": "local-executor-mcp",
    "version": "2.0.0",
}

SUPPORTED_PROTOCOLS = {"2024-11-05", "2025-03-26", "2025-06-18"}

TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "name": "executor_health",
        "description": (
            "Check connectivity to HPC inference server (Ollama or OpenAI-compatible vLLM/SGLang), "
            "live HPC RAM/CPU load (via HPC monitor sidecar or /proc), available roles, and active job queue stats. "
            "If ready_for_tasks is false (recommended_action='hpc_busy_fallback_to_lead'), the Tech Lead should execute directly."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "model": {
                    "type": "string",
                    "description": "Optional model name to verify (defaults to LOCAL_EXECUTOR_MODEL).",
                }
            },
        },
    },
    {
        "name": "submit_task",
        "description": (
            "Submit an asynchronous Multi-Agent task to Qwen on HPC. Returns a job_id immediately (<0.5s, never times out). "
            "If HPC is busy with shared Nextflow pipelines, fails fast with status='hpc_busy_fallback_to_lead' so the Tech Lead executes directly. "
            "Supports specialized roles ('developer', 'tester', 'researcher') and optional git worktree isolation."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "task": {
                    "type": "string",
                    "description": "Self-contained instructions from Tech Lead including exact paths, acceptance criteria, and test command.",
                },
                "workdir": {
                    "type": "string",
                    "description": "Absolute path to the local project workspace directory.",
                },
                "role": {
                    "type": "string",
                    "enum": ["developer", "tester", "researcher"],
                    "description": "Specialized worker role (default 'developer'; 'researcher' is strictly read-only).",
                },
                "use_worktree": {
                    "type": "boolean",
                    "description": "Isolate edits in a temporary git worktree + branch agent/<job_id> so main branch stays clean (default false).",
                },
                "context_files": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional relative file paths to preload (secrets are automatically blocked/redacted).",
                },
                "max_steps": {
                    "type": "integer",
                    "description": "Maximum ReAct tool-calling iterations (default depends on role: 8-12, max 40).",
                },
                "allow_shell": {
                    "type": "boolean",
                    "description": "Allow shell command execution for developer/tester roles (default true; ignored for researcher).",
                },
                "model": {
                    "type": "string",
                    "description": "Optional model name override.",
                },
            },
            "required": ["task", "workdir"],
        },
    },
    {
        "name": "get_task_status",
        "description": (
            "Check live progress or retrieve final results (summary, files_changed, git diff, commands_run, clarification question) "
            "of an asynchronous job submitted via submit_task or reply_task."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "job_id": {"type": "string", "description": "Job ID returned by submit_task."},
                "wait_sec": {
                    "type": "integer",
                    "description": "Optional bounded wait in seconds (0-30, default 0) before returning status.",
                },
            },
            "required": ["job_id"],
        },
    },
    {
        "name": "reply_task",
        "description": (
            "Send asynchronous follow-up instructions, answers to clarification questions, or code review feedback "
            "to an existing job_id, preserving its full conversation history and worktree. Returns immediately with status='queued'."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "job_id": {"type": "string", "description": "Existing job ID to continue."},
                "message": {"type": "string", "description": "Answer, review feedback, or fix instructions from Tech Lead."},
                "max_steps": {"type": "integer", "description": "Optional max_steps override for this turn."},
                "allow_shell": {"type": "boolean", "description": "Optional shell permission override."},
            },
            "required": ["job_id", "message"],
        },
    },
    {
        "name": "cancel_task",
        "description": "Cancel a queued or running job and optionally clean up its temporary git worktree & branch.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "job_id": {"type": "string", "description": "Job ID to cancel."},
                "cleanup_worktree": {
                    "type": "boolean",
                    "description": "If true, remove the job's temporary git worktree and branch (default false).",
                },
            },
            "required": ["job_id"],
        },
    },
    {
        "name": "list_tasks",
        "description": "List active and recent Multi-Agent jobs stored in the SQLite queue.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "status": {
                    "type": "string",
                    "description": "Optional status filter (queued, running, completed, needs_clarification, failed, cancelled).",
                },
                "limit": {
                    "type": "integer",
                    "description": "Maximum number of jobs to return (default 20, max 100).",
                },
            },
        },
    },
    {
        "name": "executor_ask",
        "description": (
            "Fast read-only synchronous consultation for short questions (<1-2 min). "
            "For multi-file analysis or long tasks, prefer submit_task(role='researcher')."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {"type": "string", "description": "Short question or drafting prompt."},
                "workdir": {"type": "string", "description": "Optional workspace path for read-only inspection."},
                "files": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional relative file paths to preload.",
                },
                "session_id": {"type": "string", "description": "Optional existing read-only session_id."},
                "model": {"type": "string", "description": "Optional model override."},
            },
            "required": ["prompt"],
        },
    },
]


class MCPServer:
    """Non-blocking Stdio MCP JSON-RPC 2.0 server backed by AsyncJobManager."""

    def __init__(
        self,
        job_manager: AsyncJobManager | None = None,
        engine: ExecutorEngine | None = None,
    ) -> None:
        client = (job_manager.client if job_manager else None) or (engine.client if engine else None) or LLMClient()
        self.jobs = job_manager or AsyncJobManager(client=client)
        self.engine = engine or ExecutorEngine(client=client)

    def handle_request(self, req: dict[str, Any]) -> dict[str, Any] | None:
        method = req.get("method")
        req_id = req.get("id")
        params = req.get("params") or {}

        if req_id is None:
            return None

        try:
            if method == "initialize":
                client_proto = str(params.get("protocolVersion", "2024-11-05"))
                proto = client_proto if client_proto in SUPPORTED_PROTOCOLS else "2024-11-05"
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "protocolVersion": proto,
                        "capabilities": {"tools": {}},
                        "serverInfo": SERVER_INFO,
                    },
                }

            if method == "ping":
                return {"jsonrpc": "2.0", "id": req_id, "result": {}}

            if method == "tools/list":
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {"tools": TOOL_DEFINITIONS},
                }

            if method == "tools/call":
                name = str(params.get("name", ""))
                args = params.get("arguments") or {}
                return self._handle_tool_call(req_id, name, args)

            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": f"Method not found: {method}"},
            }
        except Exception as exc:  # noqa: BLE001
            sys.stderr.write(f"[local-executor-mcp] Internal error: {traceback.format_exc()}\n")
            sys.stderr.flush()
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32603, "message": f"Internal error: {exc}"},
            }

    def _handle_tool_call(
        self,
        req_id: Any,
        name: str,
        args: dict[str, Any],
    ) -> dict[str, Any]:
        try:
            if name == "executor_health":
                payload = self.jobs.client.health(expected_model=args.get("model"))
                payload["server_version"] = SERVER_INFO["version"]
                payload["roles"] = {k: v.description for k, v in ROLES.items()}
                payload["role_models"] = role_model_map(list(ROLES))
                payload["queue"] = self.jobs.queue_stats()
            elif name == "submit_task":
                payload = self.jobs.submit_task(
                    task=str(args["task"]),
                    workdir=str(args["workdir"]),
                    role=str(args.get("role", "developer")),
                    use_worktree=bool(args.get("use_worktree", False)),
                    context_files=args.get("context_files"),
                    max_steps=args.get("max_steps"),
                    allow_shell=args.get("allow_shell"),
                    model=args.get("model"),
                )
            elif name == "get_task_status":
                payload = self.jobs.get_task_status(
                    job_id=str(args["job_id"]),
                    wait_sec=int(args.get("wait_sec", 0)),
                )
            elif name == "reply_task":
                payload = self.jobs.reply_task(
                    job_id=str(args["job_id"]),
                    message=str(args["message"]),
                    max_steps=args.get("max_steps"),
                    allow_shell=args.get("allow_shell"),
                )
            elif name == "cancel_task":
                payload = self.jobs.cancel_task(
                    job_id=str(args["job_id"]),
                    cleanup_worktree=bool(args.get("cleanup_worktree", False)),
                )
            elif name == "list_tasks":
                payload = self.jobs.list_tasks(
                    status=args.get("status"),
                    limit=int(args.get("limit", 20)),
                )
            elif name == "executor_ask":
                payload = self.engine.ask(
                    prompt=str(args["prompt"]),
                    workdir=args.get("workdir"),
                    files=args.get("files"),
                    session_id=args.get("session_id"),
                    model=args.get("model"),
                )
            else:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": f"Unknown tool: {name}"}],
                        "isError": True,
                    },
                }

            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [
                        {"type": "text", "text": json.dumps(payload, ensure_ascii=False, indent=2)}
                    ],
                    "isError": False,
                },
            }
        except Exception as exc:  # noqa: BLE001
            err_payload = {
                "ok": False,
                "error_type": type(exc).__name__,
                "error": str(exc),
            }
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [
                        {"type": "text", "text": json.dumps(err_payload, ensure_ascii=False, indent=2)}
                    ],
                    "isError": True,
                },
            }

    def run_stdio(self) -> None:
        try:
            for raw_line in sys.stdin:
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    req = json.loads(line)
                except json.JSONDecodeError as exc:
                    resp = {
                        "jsonrpc": "2.0",
                        "id": None,
                        "error": {"code": -32700, "message": f"Parse error: {exc}"},
                    }
                    sys.stdout.write(json.dumps(resp) + "\n")
                    sys.stdout.flush()
                    continue

                resp = self.handle_request(req)
                if resp is not None:
                    sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
                    sys.stdout.flush()
        finally:
            self.jobs.shutdown()


if __name__ == "__main__":
    os.umask(0o077)  # state DB, session logs and worktrees stay private to the user
    MCPServer().run_stdio()
