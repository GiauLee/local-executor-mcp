#!/usr/bin/env bash
# Portable Ollama Hub controller for HPC / Linux servers.
# Reads optional per-machine overrides from ~/.config/local-executor-mcp/hpc.env
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
ENV_FILE="${HOME}/.config/local-executor-mcp/hpc.env"

if [[ -f "${ENV_FILE}" ]]; then
    # shellcheck disable=SC1090
    source "${ENV_FILE}"
fi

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
PYTHON_BIN="${PYTHON_BIN:-$(command -v python3 || true)}"
OLLAMA_HOST_ADDR="${OLLAMA_HOST:-127.0.0.1:11434}"
OLLAMA_MODELS_DIR="${OLLAMA_MODELS:-${HOME}/.ollama/models}"
LOG_DIR="${REPO_DIR}/logs"
LOG_FILE="${LOG_DIR}/ollama.log"
PID_FILE="${LOG_DIR}/ollama.pid"

export OLLAMA_HOST="${OLLAMA_HOST_ADDR}"
export OLLAMA_MODELS="${OLLAMA_MODELS_DIR}"
export OLLAMA_KEEP_ALIVE="${OLLAMA_KEEP_ALIVE:-30m}"
export OLLAMA_FLASH_ATTENTION="${OLLAMA_FLASH_ATTENTION:-1}"
export OLLAMA_KV_CACHE_TYPE="${OLLAMA_KV_CACHE_TYPE:-q8_0}"
export OLLAMA_CONTEXT_LENGTH="${OLLAMA_CONTEXT_LENGTH:-32768}"
export OLLAMA_NUM_PARALLEL="${OLLAMA_NUM_PARALLEL:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-16}"

if [[ -z "${OLLAMA_BIN}" ]]; then
    echo "ERROR: ollama binary not found. Install Ollama or set OLLAMA_BIN in ${ENV_FILE}." >&2
    exit 1
fi

mkdir -p "${OLLAMA_MODELS_DIR}" "${LOG_DIR}"

has_systemd_user() {
    command -v systemctl >/dev/null 2>&1 && systemctl --user status >/dev/null 2>&1
}

cmd_start() {
    if curl -fsS "http://${OLLAMA_HOST_ADDR}/api/version" >/dev/null 2>&1; then
        echo "Ollama is already running on http://${OLLAMA_HOST_ADDR}"
        return 0
    fi

    if has_systemd_user && [[ -f "${HOME}/.config/systemd/user/ollama.service" ]]; then
        systemctl --user daemon-reload
        systemctl --user enable ollama.service >/dev/null 2>&1 || true
        systemctl --user start ollama.service
    else
        nohup "${OLLAMA_BIN}" serve >"${LOG_FILE}" 2>&1 </dev/null &
        echo $! > "${PID_FILE}"
    fi

    for _ in $(seq 1 30); do
        if curl -fsS "http://${OLLAMA_HOST_ADDR}/api/version" >/dev/null 2>&1; then
            echo "Ollama started on http://${OLLAMA_HOST_ADDR}"
            echo "Models dir: ${OLLAMA_MODELS_DIR}"
            return 0
        fi
        sleep 0.5
    done
    echo "ERROR: Ollama failed to become ready in time." >&2
    return 1
}

cmd_stop() {
    if has_systemd_user && systemctl --user is-active --quiet ollama.service 2>/dev/null; then
        systemctl --user stop ollama.service
        echo "Stopped ollama.service"
    fi
    if [[ -f "${PID_FILE}" ]]; then
        local pid
        pid=$(cat "${PID_FILE}")
        if kill -0 "${pid}" 2>/dev/null; then
            kill "${pid}" || true
            echo "Stopped background ollama (PID ${pid})"
        fi
        rm -f "${PID_FILE}"
    fi
}

cmd_status() {
    if curl -fsS "http://${OLLAMA_HOST_ADDR}/api/version" 2>/dev/null; then
        echo ""
        echo "=== Loaded Models ==="
        "${OLLAMA_BIN}" ps || true
        echo "=== Available Models ==="
        "${OLLAMA_BIN}" list || true
        echo "=== HPC Resource Monitor (:11435) ==="
        curl -fsS "http://127.0.0.1:11435/health" 2>/dev/null && echo "" || echo "(sidecar not running)"
    else
        echo "Ollama is NOT reachable on http://${OLLAMA_HOST_ADDR}"
        return 1
    fi
}

cmd_bench() {
    local model="${1:-${LOCAL_EXECUTOR_MODEL:-qwen3-coder-next-hpc}}"
    local max_tokens="${2:-64}"
    echo "Benchmarking model: ${model} (num_predict=${max_tokens}) ..."
    curl -sS "http://${OLLAMA_HOST_ADDR}/api/generate" \
        -H "Content-Type: application/json" \
        -d "{
            \"model\": \"${model}\",
            \"prompt\": \"Write a concise Python function to compute GC content of a DNA sequence.\",
            \"stream\": false,
            \"options\": {\"num_predict\": ${max_tokens}, \"temperature\": 0.1}
        }" | "${PYTHON_BIN}" -c '
import json, sys
d = json.load(sys.stdin)
if "error" in d:
    print("ERROR:", d["error"])
    sys.exit(1)
pe = d.get("prompt_eval_count", 0)
ped = d.get("prompt_eval_duration", 1) / 1e9
ec = d.get("eval_count", 0)
ed = d.get("eval_duration", 1) / 1e9
ld = d.get("load_duration", 0) / 1e9
model_name = d.get("model")
print(f"Model:        {model_name}")
print(f"Load time:    {ld:.2f} s")
print(f"Prompt eval:  {pe} tokens in {ped:.2f} s ({pe/ped if ped else 0:.2f} tok/s)")
print(f"Generation:   {ec} tokens in {ed:.2f} s ({ec/ed if ed else 0:.2f} tok/s)")
'
}

case "${1:-status}" in
    start) cmd_start ;;
    stop) cmd_stop ;;
    restart) cmd_stop; cmd_start ;;
    status) cmd_status ;;
    bench) cmd_bench "${2:-${LOCAL_EXECUTOR_MODEL:-qwen3-coder-next-hpc}}" "${3:-64}" ;;
    *)
        echo "Usage: $0 {start|stop|restart|status|bench [model] [num_predict]}"
        exit 1
        ;;
esac
