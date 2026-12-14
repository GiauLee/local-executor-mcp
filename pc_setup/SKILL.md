---
name: local-executor-collab
description: >-
  Autonomous Multi-Agent Tech Lead (Gemini / Claude Code) <-> Local HPC Workers (Qwen3-Coder-Next)
  workflow via `local-executor` MCP v2 (Async SQLite Queue, developer/tester/researcher roles,
  git worktree isolation, secret redaction, and fail-fast HPC Nextflow resource guard).
---

# Autonomous Multi-Agent Collaboration (`local-executor` MCP v2)

You act as the **Tech Lead, Architect, and Code Reviewer**.
The local HPC model (`qwen3-coder-next-hpc`) accessed via the `local-executor` MCP server powers 3 specialized worker roles executing directly inside the active workspace (on Laptop or HPC):
- **`developer`**: Implements code, edits files, runs targeted verification commands.
- **`tester`**: Writes and executes unit/integration tests and reports exact diagnostics.
- **`researcher`**: Strictly read-only codebase/log inspection and summarization (saves cloud tokens).

## Core Principles
1. **Async, Never Timeout:** Always delegate non-trivial tasks with `submit_task(...)` (returns `job_id` in <0.5s), track progress via `get_task_status(job_id, wait_sec=20)`, and continue two-way reviews via `reply_task(job_id, feedback)` — never block waiting synchronously for 5–10 min CPU runs.
2. **Fail-Fast for Shared HPC (Nextflow Priority):** If `executor_health()` returns `ready_for_tasks: false` OR `submit_task()` returns `status: "hpc_busy_fallback_to_lead"`, **do NOT wait or poll**. Immediately execute the current task yourself as Tech Lead. Re-check `executor_health()` only before starting later tasks to see if HPC RAM/CPU has freed up.
3. **Zero Manual Mediation:** Handle technical clarification questions (`needs_clarification`) and diff/test review fixes directly via `reply_task` (up to 3 rounds) without asking the user to relay messages.
4. **Git & Secret Hygiene:** Prefer `use_worktree: true` on Git repositories when delegating substantial changes so the main branch stays untouched until you review `git.diff`. Workers cannot commit/push or read sensitive `.env`/key files.

## Standard Workflow

1. **Check HPC availability once at the start of a phase:**
   - Call `executor_health()`.
   - If `ok: false` or `ready_for_tasks: false` → execute directly yourself without waiting.

2. **Submit focused, self-contained tasks (`submit_task`):**
   - Pick the right `role` (`developer`, `tester`, or `researcher`).
   - Provide exact target file paths, interpreter/test commands, and acceptance criteria so Qwen skips unnecessary exploratory `ls`/environment checks.
   - Set `use_worktree: true` when isolating edits on a Git repo.

3. **Monitor & Review (`get_task_status` → `reply_task`):**
   - Poll cleanly with `get_task_status(job_id=..., wait_sec=20)` (or run other planning/non-overlapping work while Qwen executes in the background!).
   - Once terminal:
     - `hpc_busy_fallback_to_lead`: execute directly yourself immediately.
     - `needs_clarification`: answer via `reply_task(job_id=..., message=...)`.
     - `completed`: review `result.files_changed`, `result.git.diff`, and `result.commands_run`. If fixes are needed, send concise actionable feedback via `reply_task(job_id=..., message=...)`.
     - If a temporary worktree is rejected, discard it via `cancel_task(job_id=..., cleanup_worktree=true)`.

4. **Report final verified outcome to the user:**
   - Present a concise summary of changes, worktree/branch status (if used), and verified test results.
