"""Workspace sandboxing, command guardrails, sensitive-file blocking, and secret redaction."""

from __future__ import annotations

import fnmatch
import os
import re
from pathlib import Path

SENSITIVE_FILENAME_PATTERNS = [
    ".env",
    ".env.*",
    "*.pem",
    "*.key",
    "*.p12",
    "*.pfx",
    "id_rsa",
    "id_rsa.*",
    "id_ed25519",
    "id_ed25519.*",
    "id_ecdsa",
    "id_dsa",
    "credentials.json",
    "service_account*.json",
    "oauth_creds.json",
    "google_accounts.json",
    "secrets.json",
    "secrets.yaml",
    "secrets.yml",
    ".netrc",
    ".npmrc",
    ".pypirc",
]

ALLOWED_ENV_EXAMPLES = {".env.example", ".env.template", ".env.sample"}

SECRET_VALUE_REGEXES = [
    re.compile(r"\bsk-[A-Za-z0-9_\-]{20,}\b"),
    re.compile(r"\bsk-ant-[A-Za-z0-9_\-]{20,}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"),
    re.compile(r"\bAIza[0-9A-Za-z\-_]{25,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bxox[baprs]-[0-9A-Za-z\-]{10,}\b"),
    re.compile(r"(?i)(Bearer\s+)[A-Za-z0-9\-\._~\+/=]{20,}"),
    re.compile(
        r"(?i)\b((?:api[_-]?key|secret[_-]?key|access[_-]?token|auth[_-]?token|password|passwd|private[_-]?key)\s*[:=]\s*['\"]?)([^\s'\"`,;]{8,})(['\"]?)"
    ),
]

DANGEROUS_COMMAND_PATTERNS = [
    r"(^|[;&|]\s*)rm\s+-[a-zA-Z]*r[a-zA-Z]*f[a-zA-Z]*\s+(/|\*|~|\$HOME)(\s|$)",
    r"(^|[;&|]\s*)rm\s+-[a-zA-Z]*f[a-zA-Z]*r[a-zA-Z]*\s+(/|\*|~|\$HOME)(\s|$)",
    r"(^|[;&|]\s*)(mkfs(\.\w+)?|fdisk|parted|wipefs)\b",
    r"(^|[;&|]\s*)dd\s+.*of=/dev/",
    r":\(\)\s*\{\s*:\s*\|\s*:\s*&\s*\}\s*;\s*:",
    r"(^|[;&|]\s*)(shutdown|reboot|poweroff|halt|init\s+0|init\s+6)\b",
    r"(^|[;&|]\s*)chmod\s+-R\s+777\s+/(\s|$)",
    r"(^|[;&|]\s*)chown\s+-R\s+\S+\s+/(\s|$)",
    r">\s*/dev/(sd|nvme|hd|vd)[a-z0-9]*",
    r"\b(curl|wget)\b[^|]*\|\s*(ba|z|da)?sh\b",
    r"(^|[;&|]\s*)git\s+(push|commit|reset\s+--hard|clean\s+-f[dx]*)\b",
]
_DANGEROUS_REGEXES = [re.compile(p, re.IGNORECASE) for p in DANGEROUS_COMMAND_PATTERNS]


def is_sensitive_file(path: Path) -> bool:
    """Return True if filename matches known secret/credential file patterns."""
    name = path.name.lower()
    if name in ALLOWED_ENV_EXAMPLES:
        return False
    return any(fnmatch.fnmatch(name, pat.lower()) for pat in SENSITIVE_FILENAME_PATTERNS)


def redact_secrets(text: str) -> str:
    """Mask API keys, tokens, and inline passwords before sending content to remote LLM."""
    if not text:
        return text
    out = text
    for idx, rx in enumerate(SECRET_VALUE_REGEXES):
        if idx == 7:  # Bearer <token>
            out = rx.sub(r"\1[REDACTED]", out)
        elif idx == 8:  # key=value
            out = rx.sub(r"\1[REDACTED]\3", out)
        else:
            out = rx.sub("[REDACTED]", out)
    return out


def validate_workdir(workdir: str) -> Path:
    root = Path(workdir).expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(f"Workdir does not exist: {root}")
    if not root.is_dir():
        raise NotADirectoryError(f"Workdir is not a directory: {root}")

    allowed_env = os.environ.get("LOCAL_EXECUTOR_ALLOWED_ROOTS", "").strip()
    if allowed_env:
        allowed_roots = [
            Path(p.strip()).expanduser().resolve()
            for p in allowed_env.split(os.pathsep)
            if p.strip()
        ]
        if not any(root == ar or ar in root.parents for ar in allowed_roots):
            raise PermissionError(
                f"Workdir '{root}' is outside LOCAL_EXECUTOR_ALLOWED_ROOTS ({allowed_env})."
            )
    return root


def resolve_in_workdir(workdir: Path, path_str: str) -> Path:
    if not path_str:
        return workdir
    candidate = Path(path_str).expanduser()
    if not candidate.is_absolute():
        candidate = workdir / candidate
    resolved = candidate.resolve()
    if resolved != workdir and workdir not in resolved.parents:
        raise PermissionError(
            f"Access denied: '{path_str}' resolves to '{resolved}', outside workdir '{workdir}'."
        )
    return resolved


def validate_command(command: str) -> None:
    stripped = command.strip()
    if not stripped:
        raise ValueError("Command must not be empty.")
    for regex in _DANGEROUS_REGEXES:
        if regex.search(stripped):
            raise PermissionError(
                f"Blocked command matching safety/git policy: {stripped!r}"
            )
