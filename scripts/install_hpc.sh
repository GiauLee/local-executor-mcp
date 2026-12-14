#!/usr/bin/env bash
# Portable 1-command installer for setting up an HPC / Linux server as the Qwen Inference Hub
# + local-executor-mcp v2 (Multi-Agent Async) server.
#
# Examples:
#   bash scripts/install_hpc.sh --models-dir /mnt/data/$USER/ollama_models --profile shared
#   bash scripts/install_hpc.sh --model qwen3-coder-next --profile gpu
#   bash scripts/install_hpc.sh --skip-pull
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

# Defaults (override via flags or env vars)
MODELS_DIR="${OLLAMA_MODELS:-${HOME}/.ollama/models}"
BASE_MODEL="${BASE_MODEL:-qwen3-coder-next}"
TUNED_MODEL="${LOCAL_EXECUTOR_MODEL:-qwen3-coder-next-hpc}"
PROFILE="shared"   # shared | dedicated | gpu
SKIP_PULL="0"
INSTALL_OLLAMA_IF_MISSING="0"
NUM_CTX="${OLLAMA_CONTEXT_LENGTH:-32768}"
MIN_FREE_RAM_GB="${LOCAL_EXECUTOR_MIN_FREE_RAM_GB:-150}"
MAX_LOAD="${LOCAL_EXECUTOR_MAX_LOAD:-45}"

usage() {
    cat <<EOF
Usage: $0 [options]

Options:
  --models-dir <path>       Directory to store Ollama model weights (default: ~/.ollama/models)
  --model <name>            Base Ollama model to pull (default: qwen3-coder-next)
  --tuned-name <name>       Tuned Ollama model alias to create (default: qwen3-coder-next-hpc)
  --profile <mode>          Resource profile:
                              shared    - Shared HPC (Nextflow-safe: Nice=19, IO=idle, 16-core cap, 80G RAM cap, 30m keep-alive)
                              dedicated - Dedicated CPU server (Nice=5, 20 threads, keep-alive=-1, parallel=2)
                              gpu       - GPU server (no CPU cap, keep-alive=60m, parallel=4)
  --ctx <tokens>            Context window (default: 32768)
  --min-free-ram <GB>       Fail-fast HPC monitor free RAM threshold in GB (default: 150)
  --max-load <num>          Fail-fast HPC monitor 1m CPU load threshold (default: 45)
  --install-ollama          Automatically download Ollama Linux amd64 tarball into ~/ollama if missing (no root needed)
  --skip-pull               Skip 'ollama pull' (only configure services, MCP, and tests)
  -h, --help                Show this help
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --models-dir) MODELS_DIR="$2"; shift 2 ;;
        --model) BASE_MODEL="$2"; shift 2 ;;
        --tuned-name) TUNED_MODEL="$2"; shift 2 ;;
        --profile) PROFILE="$2"; shift 2 ;;
        --ctx) NUM_CTX="$2"; shift 2 ;;
        --min-free-ram) MIN_FREE_RAM_GB="$2"; shift 2 ;;
        --max-load) MAX_LOAD="$2"; shift 2 ;;
        --install-ollama) INSTALL_OLLAMA_IF_MISSING="1"; shift ;;
        --skip-pull) SKIP_PULL="1"; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown option: $1" >&2; usage; exit 1 ;;
    esac
done

PYTHON_BIN="$(command -v python3 || true)"
if [[ -z "${PYTHON_BIN}" ]]; then
    echo "ERROR: python3 (3.10+) is required." >&2
    exit 1
fi

# 1. Detect or install Ollama (no root required)
detect_ollama() {
    if [[ -n "${OLLAMA_BIN:-}" && -x "${OLLAMA_BIN}" ]]; then
        echo "${OLLAMA_BIN}"
    elif command -v ollama >/dev/null 2>&1; then
        command -v ollama
    elif [[ -x "${HOME}/ollama/bin/ollama" ]]; then
        echo "${HOME}/ollama/bin/ollama"
    elif [[ -x "${HOME}/.local/ollama/bin/ollama" ]]; then
        echo "${HOME}/.local/ollama/bin/ollama"
    else
        echo ""
    fi
}

OLLAMA_BIN="$(detect_ollama)"
if [[ -z "${OLLAMA_BIN}" ]]; then
    if [[ "${INSTALL_OLLAMA_IF_MISSING}" == "1" ]]; then
        echo "Downloading Ollama Linux amd64 binary into ${HOME}/ollama (no root needed)..."
        mkdir -p "${HOME}/ollama"
        curl -fL "https://ollama.com/download/ollama-linux-amd64.tgz" -o "${HOME}/ollama/ollama.tgz"
        tar -xzf "${HOME}/ollama/ollama.tgz" -C "${HOME}/ollama"
        rm -f "${HOME}/ollama/ollama.tgz"
        OLLAMA_BIN="${HOME}/ollama/bin/ollama"
    else
        echo "ERROR: ollama not found. Re-run with --install-ollama or install Ollama first." >&2
        exit 1
    fi
fi

echo "=== HPC Setup Configuration ==="
echo "  Repo dir:    ${REPO_DIR}"
echo "  Python:      ${PYTHON_BIN}"
echo "  Ollama:      ${OLLAMA_BIN}"
echo "  Models dir:  ${MODELS_DIR}"
echo "  Model:       ${BASE_MODEL} -> ${TUNED_MODEL}"
echo "  Profile:     ${PROFILE}"

mkdir -p "${MODELS_DIR}" "${HOME}/.config/local-executor-mcp" "${HOME}/.config/systemd/user"
chmod +x "${REPO_DIR}/server.py" "${REPO_DIR}/hpc_monitor.py" "${SCRIPT_DIR}/ollama_hpc.sh"

# 2. Compute profile-specific resource settings
PHYS_CORES_PER_SOCKET="$(lscpu 2>/dev/null | awk -F: '/Core\(s\) per socket/ {gsub(/ /,"",$2); print $2; exit}' || true)"
PHYS_CORES_PER_SOCKET="${PHYS_CORES_PER_SOCKET:-16}"
SOCKET0_MAX=$(( PHYS_CORES_PER_SOCKET > 1 ? PHYS_CORES_PER_SOCKET - 1 : 0 ))

SYSTEMD_LIMITS=""
case "${PROFILE}" in
    shared)
        NUM_THREADS=$(( PHYS_CORES_PER_SOCKET < 16 ? PHYS_CORES_PER_SOCKET : 16 ))
        KEEP_ALIVE="30m"
        NUM_PARALLEL="1"
        CONCURRENCY="1"
        CPU_QUOTA="$(( NUM_THREADS * 100 ))%"
        SYSTEMD_LIMITS=$(cat <<EOF
CPUAffinity=0-${SOCKET0_MAX}
Nice=19
IOSchedulingClass=idle
CPUQuota=${CPU_QUOTA}
MemoryHigh=65G
MemoryMax=80G
OOMScoreAdjust=500
EOF
)
        ;;
    dedicated)
        NUM_THREADS=$(( PHYS_CORES_PER_SOCKET < 20 ? PHYS_CORES_PER_SOCKET : 20 ))
        KEEP_ALIVE="-1"
        NUM_PARALLEL="2"
        CONCURRENCY="1"
        SYSTEMD_LIMITS=$(cat <<EOF
CPUAffinity=0-${SOCKET0_MAX}
Nice=5
EOF
)
        ;;
    gpu)
        NUM_THREADS="${PHYS_CORES_PER_SOCKET}"
        KEEP_ALIVE="60m"
        NUM_PARALLEL="4"
        CONCURRENCY="4"
        SYSTEMD_LIMITS="Nice=0"
        ;;
    *)
        echo "ERROR: Invalid --profile '${PROFILE}'. Use shared, dedicated, or gpu." >&2
        exit 1
        ;;
esac

# 3. Save per-machine env file (outside git repo)
cat > "${HOME}/.config/local-executor-mcp/hpc.env" <<EOF
OLLAMA_BIN="${OLLAMA_BIN}"
PYTHON_BIN="${PYTHON_BIN}"
OLLAMA_HOST="127.0.0.1:11434"
OLLAMA_MODELS="${MODELS_DIR}"
OLLAMA_KEEP_ALIVE="${KEEP_ALIVE}"
OLLAMA_FLASH_ATTENTION="1"
OLLAMA_KV_CACHE_TYPE="q8_0"
OLLAMA_CONTEXT_LENGTH="${NUM_CTX}"
OLLAMA_NUM_PARALLEL="${NUM_PARALLEL}"
OMP_NUM_THREADS="${NUM_THREADS}"
LOCAL_EXECUTOR_MODEL="${TUNED_MODEL}"
EOF

# 4. Install systemd --user services (Ollama + HPC Resource Monitor Sidecar)
cat > "${HOME}/.config/systemd/user/ollama.service" <<EOF
[Unit]
Description=Ollama Local LLM Server (HPC Hub - ${PROFILE} profile)
After=network-online.target

[Service]
Type=simple
${SYSTEMD_LIMITS}
ExecStart=${OLLAMA_BIN} serve
Restart=on-failure
RestartSec=5
Environment="OLLAMA_HOST=127.0.0.1:11434"
Environment="OLLAMA_MODELS=${MODELS_DIR}"
Environment="OLLAMA_KEEP_ALIVE=${KEEP_ALIVE}"
Environment="OLLAMA_FLASH_ATTENTION=1"
Environment="OLLAMA_KV_CACHE_TYPE=q8_0"
Environment="OLLAMA_CONTEXT_LENGTH=${NUM_CTX}"
Environment="OLLAMA_NUM_PARALLEL=${NUM_PARALLEL}"
Environment="OMP_NUM_THREADS=${NUM_THREADS}"

[Install]
WantedBy=default.target
EOF

cat > "${HOME}/.config/systemd/user/hpc-resource-monitor.service" <<EOF
[Unit]
Description=HPC Resource Monitor Sidecar for local-executor-mcp (Read-only RAM/Load)
After=network-online.target

[Service]
Type=simple
Nice=19
ExecStart=${PYTHON_BIN} ${REPO_DIR}/hpc_monitor.py
Restart=on-failure
RestartSec=3
Environment="HPC_MONITOR_HOST=127.0.0.1"
Environment="HPC_MONITOR_PORT=11435"
Environment="LOCAL_EXECUTOR_MIN_FREE_RAM_GB=${MIN_FREE_RAM_GB}"
Environment="LOCAL_EXECUTOR_MAX_LOAD=${MAX_LOAD}"

[Install]
WantedBy=default.target
EOF

# 5. Start services
if command -v systemctl >/dev/null 2>&1 && systemctl --user status >/dev/null 2>&1; then
    systemctl --user daemon-reload
    systemctl --user enable --now ollama.service hpc-resource-monitor.service
else
    "${SCRIPT_DIR}/ollama_hpc.sh" start
    nohup "${PYTHON_BIN}" "${REPO_DIR}/hpc_monitor.py" >"${REPO_DIR}/logs/hpc_monitor.log" 2>&1 </dev/null &
fi
sleep 1

# 6. Pull model and create tuned HPC Modelfile
if [[ "${SKIP_PULL}" != "1" ]]; then
    echo "Pulling ${BASE_MODEL} into ${MODELS_DIR} ..."
    OLLAMA_HOST=127.0.0.1:11434 "${OLLAMA_BIN}" pull "${BASE_MODEL}"

    MODELFILE_TMP="$(mktemp)"
    cat > "${MODELFILE_TMP}" <<EOF
FROM ${BASE_MODEL}
PARAMETER num_ctx ${NUM_CTX}
PARAMETER num_thread ${NUM_THREADS}
PARAMETER temperature 0.1
EOF
    OLLAMA_HOST=127.0.0.1:11434 "${OLLAMA_BIN}" create "${TUNED_MODEL}" -f "${MODELFILE_TMP}"
    rm -f "${MODELFILE_TMP}"
fi

# 7. Register MCP server + skill locally on HPC (Antigravity + Claude Code)
"${PYTHON_BIN}" - "${REPO_DIR}" "${PYTHON_BIN}" "${TUNED_MODEL}" "${CONCURRENCY}" <<'PY'
import json, sys
from pathlib import Path

repo_dir, python_bin, model_name, conc = sys.argv[1:5]
entry = {
    "command": python_bin,
    "args": [str(Path(repo_dir) / "server.py")],
    "env": {
        "LOCAL_EXECUTOR_BACKEND": "ollama",
        "OLLAMA_BASE_URL": "http://127.0.0.1:11434",
        "HPC_MONITOR_URL": "http://127.0.0.1:11435/health",
        "LOCAL_EXECUTOR_MODEL": model_name,
        "LOCAL_EXECUTOR_CONCURRENCY": conc,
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
            data = {}
    data.setdefault("mcpServers", {})["local-executor"] = entry
    cfg_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(f"Updated MCP config: {cfg_path}")
PY

SKILL_DST="${HOME}/.gemini/config/skills/local-executor-collab/SKILL.md"
mkdir -p "$(dirname "${SKILL_DST}")"
cp "${REPO_DIR}/pc_setup/SKILL.md" "${SKILL_DST}"

if command -v claude >/dev/null 2>&1; then
    claude mcp remove local-executor -s user >/dev/null 2>&1 || true
    claude mcp add --scope user local-executor \
        -e LOCAL_EXECUTOR_BACKEND=ollama \
        -e OLLAMA_BASE_URL=http://127.0.0.1:11434 \
        -e HPC_MONITOR_URL=http://127.0.0.1:11435/health \
        -e LOCAL_EXECUTOR_MODEL="${TUNED_MODEL}" \
        -e LOCAL_EXECUTOR_CONCURRENCY="${CONCURRENCY}" \
        -- "${PYTHON_BIN}" "${REPO_DIR}/server.py" || true
fi

# 8. Verify unit tests + status
"${PYTHON_BIN}" -m unittest discover -s "${REPO_DIR}/tests" -v
"${SCRIPT_DIR}/ollama_hpc.sh" status

echo ""
echo "=== HPC HUB SETUP COMPLETE ==="
echo "Next on your Laptop: clone this repo, run 'bash pc_setup/install_pc.sh', then 'pc_setup/start_tunnel.sh <user>@<hpc-host>'."
