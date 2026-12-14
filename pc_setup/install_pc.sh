#!/usr/bin/env bash
# Register local-executor MCP v2 (Multi-Agent Async) on your Linux Laptop
# for Antigravity (VS Code) and optionally Claude Code CLI.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
PYTHON_BIN="$(command -v python3 || true)"

if [[ -z "${PYTHON_BIN}" ]]; then
    echo "ERROR: python3 not found in PATH. Please install Python 3.10+ first." >&2
    exit 1
fi

PY_VER="$("${PYTHON_BIN}" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
echo "Using Python ${PY_VER} at ${PYTHON_BIN}"
echo "MCP server v2 path: ${REPO_DIR}/server.py"

chmod +x "${REPO_DIR}/server.py" "${SCRIPT_DIR}/start_tunnel.sh"

# 1. Merge local-executor v2 into Antigravity MCP config(s) without overwriting other servers
"${PYTHON_BIN}" - "${REPO_DIR}" "${PYTHON_BIN}" <<'PY'
import json
import sys
from pathlib import Path

repo_dir = Path(sys.argv[1])
python_bin = sys.argv[2]

entry = {
    "command": python_bin,
    "args": [str(repo_dir / "server.py")],
    "env": {
        "LOCAL_EXECUTOR_BACKEND": "ollama",
        "OLLAMA_BASE_URL": "http://127.0.0.1:11434",
        "HPC_MONITOR_URL": "http://127.0.0.1:11435/health",
        "LOCAL_EXECUTOR_MODEL": "qwen3-coder-next-hpc",
        "LOCAL_EXECUTOR_CONCURRENCY": "1",
        "LOCAL_EXECUTOR_MAX_STEPS": "12",
        "LOCAL_EXECUTOR_TIMEOUT": "600",
    },
}

targets = [Path.home() / ".gemini" / "config" / "mcp_config.json"]
legacy = Path.home() / ".gemini" / "antigravity" / "mcp_config.json"
if legacy.parent.exists():
    targets.append(legacy)

for cfg_path in targets:
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    data = {}
    if cfg_path.exists() and cfg_path.stat().st_size > 0:
        try:
            data = json.loads(cfg_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            backup = cfg_path.with_suffix(".json.bak")
            cfg_path.replace(backup)
            print(f"Backed up invalid JSON to {backup}")
            data = {}
    if not isinstance(data, dict):
        data = {}
    servers = data.setdefault("mcpServers", {})
    servers["local-executor"] = entry
    cfg_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(f"Updated Antigravity MCP config: {cfg_path}")
PY

# 2. Install v2 collaboration skill globally for Antigravity
SKILL_DST="${HOME}/.gemini/config/skills/local-executor-collab/SKILL.md"
mkdir -p "$(dirname "${SKILL_DST}")"
cp "${SCRIPT_DIR}/SKILL.md" "${SKILL_DST}"
echo "Installed Antigravity skill: ${SKILL_DST}"

# 3. If Claude Code CLI is installed, print/register helper command
if command -v claude >/dev/null 2>&1; then
    echo "Detected Claude Code CLI — registering MCP server 'local-executor' (user scope)..."
    claude mcp remove local-executor -s user >/dev/null 2>&1 || true
    claude mcp add --scope user local-executor \
        -e LOCAL_EXECUTOR_BACKEND=ollama \
        -e OLLAMA_BASE_URL=http://127.0.0.1:11434 \
        -e HPC_MONITOR_URL=http://127.0.0.1:11435/health \
        -e LOCAL_EXECUTOR_MODEL=qwen3-coder-next-hpc \
        -e LOCAL_EXECUTOR_CONCURRENCY=1 \
        -- "${PYTHON_BIN}" "${REPO_DIR}/server.py" && echo "Registered in Claude Code!" || true
fi

# 4. Run unit test suite on Laptop
echo "Running local-executor-mcp v2 unit tests..."
"${PYTHON_BIN}" -m unittest discover -s "${REPO_DIR}/tests" -v

echo ""
echo "=== DONE! Next steps on your Linux Laptop ==="
echo "1. Open dual SSH tunnel to HPC (Ollama :11434 + Resource Monitor :11435):"
echo "   ${SCRIPT_DIR}/start_tunnel.sh <user>@<hpc-ip-or-host>"
echo "2. Verify both endpoints:"
echo "   curl -s http://127.0.0.1:11434/api/tags && echo"
echo "   curl -s http://127.0.0.1:11435/health && echo"
echo "3. In Antigravity (VS Code): '...' -> MCP Servers -> Refresh (7 v2 tools appear)."
echo "   In Claude Code: run 'claude mcp list' to confirm 'local-executor' is connected."
