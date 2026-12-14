"""Sandboxed local filesystem and shell tools with secret filtering and git safety."""

from __future__ import annotations

import os
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from security import (
    is_sensitive_file,
    redact_secrets,
    resolve_in_workdir,
    validate_command,
    validate_workdir,  # noqa: F401
)
from worktree import collect_git_diff  # noqa: F401

SKIP_DIRS = {
    ".git",
    ".hg",
    ".svn",
    ".agent-worktrees",
    "node_modules",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".venv",
    "venv",
    ".tox",
    "dist",
    "build",
}

MAX_READ_CHARS = 24000
MAX_CMD_OUTPUT_CHARS = 16000


def truncate_text(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    head = limit // 2
    tail = limit - head
    omitted = len(text) - limit
    return f"{text[:head]}\n\n... [truncated {omitted} chars] ...\n\n{text[-tail:]}"


@dataclass
class WorkspaceToolbox:
    """Executes tool calls inside a single sandboxed workspace or git worktree."""

    workdir: Path
    allow_write: bool = True
    allow_shell: bool = True
    default_cmd_timeout: int = 120
    files_changed: list[str] = field(default_factory=list)
    commands_run: list[dict[str, Any]] = field(default_factory=list)
    clarification_request: dict[str, str] | None = None

    def _rel(self, path: Path) -> str:
        try:
            return str(path.relative_to(self.workdir))
        except ValueError:
            return str(path)

    def _record_change(self, path: Path) -> None:
        rel = self._rel(path)
        if rel not in self.files_changed:
            self.files_changed.append(rel)

    def tool_schemas(self) -> list[dict[str, Any]]:
        schemas: list[dict[str, Any]] = [
            {
                "type": "function",
                "function": {
                    "name": "list_dir",
                    "description": "List files and subdirectories inside the workspace.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string", "description": "Relative path inside workdir (default '.')."},
                            "max_depth": {"type": "integer", "description": "Max depth (default 3, max 6)."},
                        },
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "search_text",
                    "description": "Search for a text or regex pattern across non-sensitive files in the workspace.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "pattern": {"type": "string", "description": "Regex or substring to search for."},
                            "path": {"type": "string", "description": "Subdirectory or file path inside workdir (default '.')."},
                            "max_results": {"type": "integer", "description": "Max matching lines (default 50)."},
                        },
                        "required": ["pattern"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "Read a text file with line numbers (sensitive credential files are blocked).",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string", "description": "File path inside workdir."},
                            "start_line": {"type": "integer", "description": "1-based start line (default 1)."},
                            "end_line": {"type": "integer", "description": "1-based inclusive end line (default 250)."},
                        },
                        "required": ["path"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "ask_planner",
                    "description": "Pause execution and ask the Tech Lead (Claude/Gemini) when requirements are ambiguous or blocked.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "question": {"type": "string", "description": "Specific question for the Tech Lead."},
                            "context": {"type": "string", "description": "Brief summary of what you already inspected."},
                        },
                        "required": ["question"],
                    },
                },
            },
        ]

        if self.allow_write:
            schemas.extend(
                [
                    {
                        "type": "function",
                        "function": {
                            "name": "write_file",
                            "description": "Create or overwrite a file inside workdir.",
                            "parameters": {
                                "type": "object",
                                "properties": {
                                    "path": {"type": "string", "description": "File path inside workdir."},
                                    "content": {"type": "string", "description": "Full file contents."},
                                },
                                "required": ["path", "content"],
                            },
                        },
                    },
                    {
                        "type": "function",
                        "function": {
                            "name": "edit_file",
                            "description": "Replace an exact target snippet inside an existing file.",
                            "parameters": {
                                "type": "object",
                                "properties": {
                                    "path": {"type": "string", "description": "File path inside workdir."},
                                    "target": {"type": "string", "description": "Exact existing text to replace."},
                                    "replacement": {"type": "string", "description": "New text to substitute."},
                                    "replace_all": {"type": "boolean", "description": "Replace all occurrences (default false)."},
                                },
                                "required": ["path", "target", "replacement"],
                            },
                        },
                    },
                ]
            )

        if self.allow_shell:
            schemas.append(
                {
                    "type": "function",
                    "function": {
                        "name": "run_command",
                        "description": "Run a shell command inside workdir (tests, linters, scripts; git commit/push and destructive commands are blocked).",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "command": {"type": "string", "description": "Shell command to run."},
                                "timeout_sec": {"type": "integer", "description": "Timeout in seconds (default 120, max 600)."},
                            },
                            "required": ["command"],
                        },
                    },
                }
            )
        return schemas

    def dispatch(self, name: str, arguments: dict[str, Any]) -> str:
        try:
            if name == "list_dir":
                return self.list_dir(
                    path=str(arguments.get("path", ".")),
                    max_depth=int(arguments.get("max_depth", 3)),
                )
            if name == "search_text":
                return self.search_text(
                    pattern=str(arguments["pattern"]),
                    path=str(arguments.get("path", ".")),
                    max_results=int(arguments.get("max_results", 50)),
                )
            if name == "read_file":
                return self.read_file(
                    path=str(arguments["path"]),
                    start_line=int(arguments.get("start_line", 1)),
                    end_line=int(arguments.get("end_line", 250)),
                )
            if name == "write_file":
                if not self.allow_write:
                    return "ERROR: write_file is disabled for this role."
                return self.write_file(
                    path=str(arguments["path"]),
                    content=str(arguments["content"]),
                )
            if name == "edit_file":
                if not self.allow_write:
                    return "ERROR: edit_file is disabled for this role."
                return self.edit_file(
                    path=str(arguments["path"]),
                    target=str(arguments["target"]),
                    replacement=str(arguments["replacement"]),
                    replace_all=bool(arguments.get("replace_all", False)),
                )
            if name == "run_command":
                if not self.allow_shell:
                    return "ERROR: run_command is disabled for this role."
                return self.run_command(
                    command=str(arguments["command"]),
                    timeout_sec=int(arguments.get("timeout_sec", self.default_cmd_timeout)),
                )
            if name == "ask_planner":
                self.clarification_request = {
                    "question": str(arguments["question"]),
                    "context": str(arguments.get("context", "")),
                }
                return "Clarification request recorded. Stopping execution so the Tech Lead can respond."
            return f"ERROR: Unknown tool '{name}'."
        except Exception as exc:  # noqa: BLE001
            return f"ERROR ({type(exc).__name__}): {exc}"

    def list_dir(self, path: str = ".", max_depth: int = 3) -> str:
        target = resolve_in_workdir(self.workdir, path)
        if not target.exists():
            return f"ERROR: Path not found: {path}"
        if not target.is_dir():
            return f"File: {self._rel(target)} ({target.stat().st_size} bytes)"

        depth_limit = max(1, min(max_depth, 6))
        lines: list[str] = []
        max_entries = 300

        def walk(current: Path, depth: int) -> None:
            if depth > depth_limit or len(lines) >= max_entries:
                return
            try:
                entries = sorted(current.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
            except PermissionError:
                lines.append(f"{'  ' * (depth - 1)}[permission denied]")
                return
            for entry in entries:
                if len(lines) >= max_entries:
                    lines.append("... [truncated at 300 entries]")
                    return
                if entry.name in SKIP_DIRS:
                    continue
                indent = "  " * (depth - 1)
                if entry.is_dir():
                    lines.append(f"{indent}{entry.name}/")
                    walk(entry, depth + 1)
                else:
                    marker = " [sensitive-blocked]" if is_sensitive_file(entry) else ""
                    lines.append(f"{indent}{entry.name}{marker}")

        walk(target, 1)
        return "\n".join(lines) if lines else "(empty directory)"

    def search_text(self, pattern: str, path: str = ".", max_results: int = 50) -> str:
        target = resolve_in_workdir(self.workdir, path)
        if not target.exists():
            return f"ERROR: Path not found: {path}"
        try:
            regex = re.compile(pattern)
        except re.error as exc:
            return f"ERROR: Invalid regex '{pattern}': {exc}"

        results: list[str] = []
        limit = max(1, min(max_results, 200))

        files_to_scan: list[Path] = []
        if target.is_file():
            if is_sensitive_file(target):
                return f"ERROR: Access blocked for sensitive file: {self._rel(target)}"
            files_to_scan.append(target)
        else:
            for root, dirs, files in os.walk(target):
                dirs[:] = [d for d in sorted(dirs) if d not in SKIP_DIRS]
                for fname in sorted(files):
                    fpath = Path(root) / fname
                    if is_sensitive_file(fpath):
                        continue
                    if fpath.is_symlink():
                        try:
                            resolve_in_workdir(self.workdir, str(fpath))
                        except PermissionError:
                            continue
                    files_to_scan.append(fpath)

        for fpath in files_to_scan:
            if len(results) >= limit:
                break
            try:
                if fpath.stat().st_size > 2_000_000:
                    continue
                with fpath.open("r", encoding="utf-8", errors="ignore") as fh:
                    for lineno, line in enumerate(fh, start=1):
                        if regex.search(line):
                            results.append(f"{self._rel(fpath)}:{lineno}: {redact_secrets(line.rstrip())}")
                            if len(results) >= limit:
                                break
            except OSError:
                continue

        if not results:
            return f"No matches found for pattern: {pattern}"
        return truncate_text("\n".join(results), MAX_READ_CHARS)

    def read_file(self, path: str, start_line: int = 1, end_line: int = 250) -> str:
        target = resolve_in_workdir(self.workdir, path)
        if not target.exists():
            return f"ERROR: File not found: {path}"
        if target.is_dir():
            return f"ERROR: '{path}' is a directory. Use list_dir instead."
        if is_sensitive_file(target):
            raise PermissionError(
                f"Blocked reading sensitive credential file '{self._rel(target)}' (secret protection policy)."
            )

        start = max(1, start_line)
        end = max(start, min(end_line, start + 500))
        with target.open("r", encoding="utf-8", errors="replace") as fh:
            all_lines = fh.readlines()

        total = len(all_lines)
        selected = all_lines[start - 1 : end]
        numbered = [
            f"{i}: {redact_secrets(line.rstrip())}"
            for i, line in enumerate(selected, start=start)
        ]
        header = f"File: {self._rel(target)} (showing lines {start}-{min(end, total)} of {total})\n"
        return truncate_text(header + "\n".join(numbered), MAX_READ_CHARS)

    def write_file(self, path: str, content: str) -> str:
        target = resolve_in_workdir(self.workdir, path)
        if is_sensitive_file(target):
            raise PermissionError(f"Blocked writing sensitive file '{self._rel(target)}'.")
        target.parent.mkdir(parents=True, exist_ok=True)
        target = resolve_in_workdir(self.workdir, path)
        target.write_text(content, encoding="utf-8")
        self._record_change(target)
        return f"OK: Wrote {len(content)} chars to {self._rel(target)}"

    def edit_file(
        self,
        path: str,
        target: str,
        replacement: str,
        replace_all: bool = False,
    ) -> str:
        fpath = resolve_in_workdir(self.workdir, path)
        if not fpath.exists():
            return f"ERROR: File not found: {path}"
        if is_sensitive_file(fpath):
            raise PermissionError(f"Blocked editing sensitive file '{self._rel(fpath)}'.")
        text = fpath.read_text(encoding="utf-8", errors="replace")
        count = text.count(target)
        if count == 0:
            return f"ERROR: Target snippet not found in {self._rel(fpath)}. Read the file again and match exact whitespace."
        if count > 1 and not replace_all:
            return (
                f"ERROR: Target snippet matched {count} times in {self._rel(fpath)}. "
                "Provide more surrounding context or set replace_all=true."
            )
        new_text = text.replace(target, replacement) if replace_all else text.replace(target, replacement, 1)
        fpath.write_text(new_text, encoding="utf-8")
        self._record_change(fpath)
        replaced = count if replace_all else 1
        return f"OK: Replaced {replaced} occurrence(s) in {self._rel(fpath)}"

    def run_command(self, command: str, timeout_sec: int = 120) -> str:
        validate_command(command)
        bounded_timeout = max(5, min(timeout_sec, 600))
        try:
            proc = subprocess.run(
                command,
                shell=True,
                cwd=str(self.workdir),
                capture_output=True,
                text=True,
                timeout=bounded_timeout,
            )
            combined = ""
            if proc.stdout:
                combined += proc.stdout
            if proc.stderr:
                combined += ("\n--- STDERR ---\n" if combined else "--- STDERR ---\n") + proc.stderr
            scrubbed = redact_secrets(combined.strip())
            output = truncate_text(scrubbed, MAX_CMD_OUTPUT_CHARS)
            self.commands_run.append(
                {
                    "command": command,
                    "exit_code": proc.returncode,
                    "output": truncate_text(output, 4000),
                }
            )
            return f"EXIT CODE: {proc.returncode}\n{output or '(no output)'}"
        except subprocess.TimeoutExpired:
            self.commands_run.append(
                {
                    "command": command,
                    "exit_code": -1,
                    "output": f"Timed out after {bounded_timeout}s",
                }
            )
            return f"ERROR: Command timed out after {bounded_timeout}s."
