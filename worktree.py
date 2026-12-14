"""Git worktree isolation helpers for Multi-Agent execution."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

MAX_GIT_DIFF_CHARS = 24000


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    head = limit // 2
    tail = limit - head
    return f"{text[:head]}\n\n... [truncated {len(text) - limit} chars] ...\n\n{text[-tail:]}"


def get_git_root(workdir: Path) -> Path | None:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"],
            cwd=str(workdir),
            capture_output=True,
            text=True,
            timeout=10,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return Path(proc.stdout.strip()).resolve()
    except Exception:  # noqa: BLE001
        pass
    return None


def _ensure_git_exclude(repo_root: Path, entry: str = ".agent-worktrees/") -> None:
    exclude = repo_root / ".git" / "info" / "exclude"
    if not exclude.parent.is_dir():
        return
    try:
        existing = exclude.read_text(encoding="utf-8") if exclude.exists() else ""
        if entry not in existing.splitlines():
            with exclude.open("a", encoding="utf-8") as fh:
                if existing and not existing.endswith("\n"):
                    fh.write("\n")
                fh.write(f"{entry}\n")
    except OSError:
        pass


@dataclass
class WorktreeHandle:
    repo_root: Path
    worktree_path: Path
    branch_name: str
    effective_workdir: Path


def create_worktree(workdir: Path, job_id: str) -> WorktreeHandle:
    """Create an isolated git worktree + branch for a job while preserving relative subdir."""
    repo_root = get_git_root(workdir)
    if repo_root is None:
        raise RuntimeError(f"use_worktree=true requires '{workdir}' to be inside a Git repository.")

    rel_sub = workdir.resolve().relative_to(repo_root)
    wt_base = repo_root / ".agent-worktrees"
    wt_base.mkdir(parents=True, exist_ok=True)
    _ensure_git_exclude(repo_root, ".agent-worktrees/")

    wt_path = wt_base / job_id
    branch = f"agent/{job_id}"
    proc = subprocess.run(
        ["git", "worktree", "add", "-b", branch, str(wt_path), "HEAD"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        timeout=30,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Failed to create git worktree: {proc.stderr.strip() or proc.stdout.strip()}")

    effective = (wt_path / rel_sub).resolve() if str(rel_sub) != "." else wt_path.resolve()
    return WorktreeHandle(
        repo_root=repo_root,
        worktree_path=wt_path.resolve(),
        branch_name=branch,
        effective_workdir=effective,
    )


def remove_worktree(repo_root: Path, worktree_path: Path, branch_name: str | None = None) -> dict[str, Any]:
    removed_wt = False
    removed_branch = False
    errors: list[str] = []

    if worktree_path.exists():
        proc = subprocess.run(
            ["git", "worktree", "remove", "--force", str(worktree_path)],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=20,
        )
        if proc.returncode == 0:
            removed_wt = True
        else:
            errors.append(proc.stderr.strip() or proc.stdout.strip())

    if branch_name:
        proc_b = subprocess.run(
            ["git", "branch", "-D", branch_name],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=15,
        )
        if proc_b.returncode == 0:
            removed_branch = True

    return {"removed_worktree": removed_wt, "removed_branch": removed_branch, "errors": errors}


def collect_git_diff(workdir: Path) -> dict[str, Any]:
    """Return git branch, status, and diff if workdir is inside a git repository."""
    try:
        check = subprocess.run(
            ["git", "rev-parse", "--is-inside-work-tree"],
            cwd=str(workdir),
            capture_output=True,
            text=True,
            timeout=10,
        )
        if check.returncode != 0:
            return {"is_git_repo": False, "branch": "", "status": "", "diff": ""}

        branch_proc = subprocess.run(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            cwd=str(workdir),
            capture_output=True,
            text=True,
            timeout=10,
        )
        status_proc = subprocess.run(
            ["git", "status", "--short"],
            cwd=str(workdir),
            capture_output=True,
            text=True,
            timeout=10,
        )
        diff_proc = subprocess.run(
            ["git", "diff"],
            cwd=str(workdir),
            capture_output=True,
            text=True,
            timeout=15,
        )
        return {
            "is_git_repo": True,
            "branch": branch_proc.stdout.strip(),
            "status": status_proc.stdout.strip(),
            "diff": _truncate(diff_proc.stdout.strip(), MAX_GIT_DIFF_CHARS),
        }
    except Exception:  # noqa: BLE001
        return {"is_git_repo": False, "branch": "", "status": "", "diff": ""}
