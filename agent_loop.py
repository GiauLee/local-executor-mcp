"""Multi-turn ReAct / tool-calling execution engine with role profiles, progress hooks, and cancellation."""

from __future__ import annotations

import json
import os
import re
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from llm_client import LLMClient
from model_profiles import get_profile, resolve_model
from local_tools import WorkspaceToolbox, truncate_text
from roles import get_role
from security import is_sensitive_file, redact_secrets, resolve_in_workdir, validate_workdir
from worktree import collect_git_diff

_TOOL_CALL_TAG_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


def _strip_think(text: str) -> str:
    """Remove <think>...</think> blocks (also an unterminated leading one) from model output."""
    if not text:
        return ""
    out = _THINK_RE.sub("", text)
    if "<think>" in out:  # unterminated block: drop everything after the opening tag
        out = out.split("<think>", 1)[0]
    return out.strip()


def _prompt_tools_block(tools: list[dict[str, Any]]) -> str:
    lines = [
        "You have these tools. To call one, reply with ONLY a block like:",
        '<tool_call>{"name": "<tool name>", "arguments": {...}}</tool_call>',
        "One call per block; after the tool result arrives, continue. When finished, answer in plain text without any block.",
        "",
        "Tools:",
    ]
    for t in tools:
        fn = t.get("function", {})
        lines.append(f"- {fn.get('name')}: {fn.get('description', '')}")
        lines.append(f"  parameters (JSON schema): {json.dumps(fn.get('parameters', {}), ensure_ascii=False)}")
    return "\n".join(lines)


def _default_session_dir() -> Path:
    raw = os.environ.get("LOCAL_EXECUTOR_SESSION_DIR")
    if raw:
        return Path(raw).expanduser()
    return Path.home() / ".cache" / "local-executor-mcp" / "sessions"


def _parse_fallback_tool_calls(content: str) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []
    matches = list(_TOOL_CALL_TAG_RE.finditer(content or ""))
    if not matches:
        matches = list(_JSON_FENCE_RE.finditer(content or ""))
    for match in matches:
        try:
            obj = json.loads(match.group(1))
            if isinstance(obj, dict) and "name" in obj:
                args = obj.get("arguments", {})
                if isinstance(args, str):
                    args = json.loads(args)
                calls.append({"function": {"name": obj["name"], "arguments": args}})
        except Exception:  # noqa: BLE001
            continue
    return calls


def _extract_tool_calls(message: dict[str, Any]) -> list[tuple[str, str, dict[str, Any]]]:
    raw_calls = message.get("tool_calls") or []
    if not raw_calls and message.get("content"):
        raw_calls = _parse_fallback_tool_calls(str(message["content"]))

    parsed: list[tuple[str, str, dict[str, Any]]] = []
    for idx, call in enumerate(raw_calls):
        if not isinstance(call, dict):
            continue
        fn = call.get("function")
        if not isinstance(fn, dict):
            continue
        name = str(fn.get("name", "")).strip()
        if not name:
            continue
        call_id = str(call.get("id") or f"call_{idx}")
        args = fn.get("arguments", {})
        if isinstance(args, str):
            try:
                args = json.loads(args) if args.strip() else {}
            except json.JSONDecodeError:
                args = {"_raw": args}
        if not isinstance(args, dict):
            args = {}
        parsed.append((call_id, name, args))
    return parsed


def load_context_files(workdir: Path, context_files: list[str] | None) -> str:
    if not context_files:
        return ""
    chunks: list[str] = []
    for rel in context_files[:10]:
        try:
            fpath = resolve_in_workdir(workdir, rel)
            if is_sensitive_file(fpath):
                chunks.append(f"### Context file: {rel}\n(blocked: sensitive credential file)")
                continue
            if fpath.is_file():
                text = redact_secrets(fpath.read_text(encoding="utf-8", errors="replace"))
                chunks.append(f"### Context file: {rel}\n```\n{truncate_text(text, 8000)}\n```")
            else:
                chunks.append(f"### Context file: {rel}\n(not found or is a directory)")
        except Exception as exc:  # noqa: BLE001
            chunks.append(f"### Context file: {rel}\n(error reading: {exc})")
    return "\n\n".join(chunks)


def check_resources_or_busy_payload(
    client: Any,
    session_id: str,
    model: str,
    workdir: Path | None,
    role: str = "developer",
) -> dict[str, Any] | None:
    resource_fn = getattr(client, "resource_status", None)
    if not callable(resource_fn):
        return None
    res_info = resource_fn()
    if res_info.get("available", True):
        return None
    return {
        "session_id": session_id,
        "role": role,
        "model": model,
        "workdir": str(workdir) if workdir else None,
        "status": "hpc_busy_fallback_to_lead",
        "recommended_action": "execute_directly_with_lead_model",
        "summary": (
            "HPC is currently busy with other shared workloads (e.g., Nextflow): "
            f"{res_info.get('reason', 'insufficient free RAM or high CPU load')}. "
            "Do NOT wait or poll. Tech Lead (Claude/Gemini) should execute this task directly now, "
            "and re-check executor_health on future tasks to resume Qwen when HPC resources free up."
        ),
        "resources": res_info,
        "clarification": None,
        "files_changed": [],
        "commands_run": [],
        "git": {"is_git_repo": False, "branch": "", "status": "", "diff": ""},
        "metrics": {"steps_used": 0, "prompt_tokens": 0, "eval_tokens": 0, "elapsed_sec": 0.0},
    }


def run_react_turn(
    *,
    client: LLMClient,
    session_id: str,
    role: str,
    model: str,
    workdir: Path | None,
    allow_write: bool,
    allow_shell: bool,
    messages: list[dict[str, Any]],
    max_steps: int,
    audit_fn: Callable[[dict[str, Any]], None] | None = None,
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Execute one multi-step ReAct turn, mutating `messages` in-place."""
    busy_payload = check_resources_or_busy_payload(client, session_id, model, workdir, role=role)
    if busy_payload is not None:
        if audit_fn:
            audit_fn({"type": "hpc_busy_fallback", "resources": busy_payload["resources"]})
        return busy_payload

    started = time.time()
    toolbox = (
        WorkspaceToolbox(
            workdir=workdir,
            allow_write=allow_write,
            allow_shell=allow_shell,
        )
        if workdir is not None
        else None
    )
    tools = toolbox.tool_schemas() if toolbox is not None else None
    profile = get_profile(model)
    send_messages: Any = messages
    if tools and not profile.native_tools:
        # Prompt-based tool calling: describe tools in the system message, do not send `tools=`.
        prompt_tools = tools
        tools = None
        block = _prompt_tools_block(prompt_tools)
    else:
        block = ""

    steps_used = 0
    prompt_tokens = 0
    eval_tokens = 0
    status = "completed"
    summary = ""
    clarification: dict[str, str] | None = None
    step_limit = max(1, min(max_steps, 40))

    for step in range(1, step_limit + 1):
        if cancel_check and cancel_check():
            status = "cancelled"
            summary = "Task cancelled by Tech Lead."
            break

        steps_used = step
        if progress_cb:
            progress_cb(
                {
                    "current_step": step,
                    "max_steps": step_limit,
                    "phase": "waiting_llm",
                    "files_changed": list(toolbox.files_changed) if toolbox else [],
                    "elapsed_sec": round(time.time() - started, 1),
                }
            )

        if block:
            send_messages = [
                {"role": "user", "content": f"Tool result ({m.get('tool_name', 'tool')}):\n{m.get('content', '')}"}
                if m.get("role") == "tool"
                else dict(m)
                for m in messages
            ]
            if send_messages and send_messages[0].get("role") == "system":
                send_messages[0]["content"] = f"{send_messages[0].get('content', '')}\n\n{block}"
            else:
                send_messages.insert(0, {"role": "system", "content": block})
        resp = client.chat(model=model, messages=send_messages, tools=tools)
        prompt_tokens += int(resp.get("prompt_eval_count", 0))
        eval_tokens += int(resp.get("eval_count", 0))

        msg = resp.get("message") or {}
        raw_content = str(msg.get("content") or "")
        tool_calls = _extract_tool_calls({**msg, "content": _strip_think(raw_content)} if "<think>" in raw_content else msg)
        # Drop reasoning blocks; `message.thinking` is intentionally ignored (never stored in history).
        content = _strip_think(raw_content)

        assistant_record: dict[str, Any] = {"role": "assistant", "content": content}
        if msg.get("tool_calls"):
            assistant_record["tool_calls"] = msg["tool_calls"]
        messages.append(assistant_record)

        if not tool_calls or toolbox is None:
            summary = content.strip()
            status = "completed"
            break

        for call_id, tool_name, tool_args in tool_calls:
            if cancel_check and cancel_check():
                status = "cancelled"
                summary = "Task cancelled by Tech Lead during tool execution."
                break

            result_text = toolbox.dispatch(tool_name, tool_args)
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call_id,
                    "tool_name": tool_name,
                    "content": result_text,
                }
            )
            if audit_fn:
                audit_fn(
                    {
                        "type": "tool_call",
                        "step": step,
                        "tool": tool_name,
                        "args": tool_args,
                        "result_preview": truncate_text(result_text, 600),
                    }
                )
            if progress_cb:
                progress_cb(
                    {
                        "current_step": step,
                        "max_steps": step_limit,
                        "phase": "tool_done",
                        "last_tool": tool_name,
                        "files_changed": list(toolbox.files_changed),
                        "commands_count": len(toolbox.commands_run),
                        "elapsed_sec": round(time.time() - started, 1),
                    }
                )
            if toolbox.clarification_request is not None:
                clarification = toolbox.clarification_request
                break

        if status == "cancelled":
            break
        if clarification is not None:
            status = "needs_clarification"
            summary = clarification["question"]
            break
    else:
        status = "max_steps_reached"
        summary = (
            f"Reached max_steps={step_limit} before finishing. "
            "Review partial changes/logs and call reply_task to continue or refine."
        )

    elapsed = round(time.time() - started, 2)
    git_info = (
        collect_git_diff(workdir)
        if (workdir is not None and allow_write)
        else {"is_git_repo": False, "branch": "", "status": "", "diff": ""}
    )

    result: dict[str, Any] = {
        "session_id": session_id,
        "role": role,
        "model": model,
        "workdir": str(workdir) if workdir else None,
        "status": status,
        "summary": summary,
        "clarification": clarification,
        "files_changed": toolbox.files_changed if toolbox else [],
        "commands_run": toolbox.commands_run if toolbox else [],
        "git": git_info,
        "metrics": {
            "steps_used": steps_used,
            "prompt_tokens": prompt_tokens,
            "eval_tokens": eval_tokens,
            "elapsed_sec": elapsed,
        },
    }
    if audit_fn:
        audit_fn(
            {
                "type": "turn_complete",
                "status": status,
                "steps_used": steps_used,
                "elapsed_sec": elapsed,
                "files_changed": result["files_changed"],
            }
        )
    return result


@dataclass
class ExecutorSession:
    session_id: str
    role: str
    workdir: Path | None
    model: str
    allow_write: bool
    allow_shell: bool
    messages: list[dict[str, Any]] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    total_turns: int = 0
    total_steps: int = 0
    files_changed: list[str] = field(default_factory=list)
    commands_run: list[dict[str, Any]] = field(default_factory=list)


class ExecutorEngine:
    """Synchronous engine used for fast read-only `executor_ask` and backwards compatibility."""

    def __init__(
        self,
        client: LLMClient | None = None,
        default_model: str | None = None,
        default_max_steps: int | None = None,
    ) -> None:
        self.client = client or LLMClient()
        self.default_model = default_model or resolve_model(None)
        self._explicit_default = bool(default_model)
        self.default_max_steps = default_max_steps or int(
            os.environ.get("LOCAL_EXECUTOR_MAX_STEPS", "12")
        )
        self.sessions: dict[str, ExecutorSession] = {}
        self.session_dir = _default_session_dir()

    def _model_for(self, role: str) -> str:
        return self.default_model if self._explicit_default else resolve_model(role)

    def _audit_log(self, session_id: str, event: dict[str, Any]) -> None:
        try:
            self.session_dir.mkdir(parents=True, exist_ok=True)
            log_path = self.session_dir / f"{session_id}.jsonl"
            with log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"ts": time.time(), **event}, ensure_ascii=False) + "\n")
        except OSError:
            pass

    def run_task(
        self,
        task: str,
        workdir: str,
        context_files: list[str] | None = None,
        session_id: str | None = None,
        max_steps: int | None = None,
        allow_shell: bool = True,
        model: str | None = None,
        role: str = "developer",
    ) -> dict[str, Any]:
        root = validate_workdir(workdir)
        role_spec = get_role(role)
        chosen_model = model or self._model_for(role_spec.name)
        eff_write = role_spec.allow_write
        eff_shell = role_spec.allow_shell and allow_shell

        if session_id and session_id in self.sessions:
            session = self.sessions[session_id]
            session.workdir = root
            session.allow_write = eff_write
            session.allow_shell = eff_shell
            if model:
                session.model = chosen_model
        else:
            sid = session_id or f"exec-{uuid.uuid4().hex[:10]}"
            session = ExecutorSession(
                session_id=sid,
                role=role_spec.name,
                workdir=root,
                model=chosen_model,
                allow_write=eff_write,
                allow_shell=eff_shell,
                messages=[{"role": "system", "content": role_spec.system_prompt}],
            )
            self.sessions[sid] = session

        context_blob = load_context_files(root, context_files)
        user_content = f"Workspace: {root}\n\nTask from Tech Lead:\n{task}"
        if context_blob:
            user_content += f"\n\nPreloaded context files:\n{context_blob}"
        session.messages.append({"role": "user", "content": user_content})
        self._audit_log(session.session_id, {"type": "planner_task", "role": role_spec.name, "task": task})

        res = run_react_turn(
            client=self.client,
            session_id=session.session_id,
            role=session.role,
            model=session.model,
            workdir=session.workdir,
            allow_write=session.allow_write,
            allow_shell=session.allow_shell,
            messages=session.messages,
            max_steps=max_steps or role_spec.default_max_steps,
            audit_fn=lambda ev: self._audit_log(session.session_id, ev),
        )
        session.total_turns += 1
        session.total_steps += res["metrics"]["steps_used"]
        session.updated_at = time.time()
        return res

    def reply(
        self,
        session_id: str,
        message: str,
        max_steps: int | None = None,
        allow_shell: bool | None = None,
    ) -> dict[str, Any]:
        if session_id not in self.sessions:
            raise KeyError(f"Unknown session_id '{session_id}'.")
        session = self.sessions[session_id]
        if allow_shell is not None:
            session.allow_shell = allow_shell
        session.messages.append({"role": "user", "content": f"Tech Lead follow-up:\n{message}"})
        self._audit_log(session.session_id, {"type": "planner_reply", "message": message})
        res = run_react_turn(
            client=self.client,
            session_id=session.session_id,
            role=session.role,
            model=session.model,
            workdir=session.workdir,
            allow_write=session.allow_write,
            allow_shell=session.allow_shell,
            messages=session.messages,
            max_steps=max_steps or self.default_max_steps,
            audit_fn=lambda ev: self._audit_log(session.session_id, ev),
        )
        session.total_turns += 1
        session.total_steps += res["metrics"]["steps_used"]
        session.updated_at = time.time()
        return res

    def ask(
        self,
        prompt: str,
        workdir: str | None = None,
        files: list[str] | None = None,
        session_id: str | None = None,
        model: str | None = None,
        max_steps: int = 4,
    ) -> dict[str, Any]:
        root = validate_workdir(workdir) if workdir else None
        role_spec = get_role("researcher")
        chosen_model = model or self._model_for("researcher")

        if session_id and session_id in self.sessions:
            session = self.sessions[session_id]
            if root is not None:
                session.workdir = root
        else:
            sid = session_id or f"ask-{uuid.uuid4().hex[:10]}"
            session = ExecutorSession(
                session_id=sid,
                role="researcher",
                workdir=root,
                model=chosen_model,
                allow_write=False,
                allow_shell=False,
                messages=[{"role": "system", "content": role_spec.system_prompt}],
            )
            self.sessions[sid] = session

        user_content = prompt
        if root is not None:
            context_blob = load_context_files(root, files)
            user_content = f"Workspace (read-only): {root}\n\nRequest from Tech Lead:\n{prompt}"
            if context_blob:
                user_content += f"\n\nPreloaded files:\n{context_blob}"
        session.messages.append({"role": "user", "content": user_content})
        return run_react_turn(
            client=self.client,
            session_id=session.session_id,
            role="researcher",
            model=session.model,
            workdir=session.workdir,
            allow_write=False,
            allow_shell=False,
            messages=session.messages,
            max_steps=max_steps,
            audit_fn=lambda ev: self._audit_log(session.session_id, ev),
        )
