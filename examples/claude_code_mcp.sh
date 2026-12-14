#!/usr/bin/env bash
# Register local-executor-mcp v2 in Claude Code CLI (user scope).
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="$(command -v python3)"

claude mcp remove local-executor -s user >/dev/null 2>&1 || true
claude mcp add --scope user local-executor \
    -e LOCAL_EXECUTOR_BACKEND=ollama \
    -e OLLAMA_BASE_URL=http://127.0.0.1:11434 \
    -e HPC_MONITOR_URL=http://127.0.0.1:11435/health \
    -e LOCAL_EXECUTOR_MODEL=qwen3-coder-next-hpc \
    -e LOCAL_EXECUTOR_CONCURRENCY=1 \
    -- "${PYTHON_BIN}" "${REPO_DIR}/server.py"

claude mcp list
