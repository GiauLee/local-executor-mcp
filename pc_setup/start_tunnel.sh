#!/usr/bin/env bash
# Open and maintain an encrypted SSH tunnel from your Linux Laptop to HPC:
#   - 127.0.0.1:11434 -> HPC Ollama (qwen3-coder-next-hpc)
#   - 127.0.0.1:11435 -> HPC Resource Monitor Sidecar (live RAM/load for Nextflow guard)
#
# Usage:
#   ./start_tunnel.sh <user@hpc-host> [ssh_port]
set -euo pipefail

HPC_TARGET="${1:-${HPC_SSH_TARGET:-}}"
SSH_PORT="${2:-${HPC_SSH_PORT:-22}}"
LOCAL_OLLAMA_PORT="${LOCAL_OLLAMA_PORT:-11434}"
LOCAL_MONITOR_PORT="${LOCAL_MONITOR_PORT:-11435}"

if [[ -z "${HPC_TARGET}" ]]; then
    echo "Usage: $0 <user@hpc-host> [ssh_port]"
    echo "Or set HPC_SSH_TARGET in your environment (e.g. export HPC_SSH_TARGET=alice@hpc.example.org)."
    exit 1
fi

echo "Opening dual SSH tunnel to ${HPC_TARGET} (port ${SSH_PORT}):"
echo "  • Ollama API:  127.0.0.1:${LOCAL_OLLAMA_PORT} -> HPC 127.0.0.1:11434"
echo "  • HPC Monitor: 127.0.0.1:${LOCAL_MONITOR_PORT} -> HPC 127.0.0.1:11435"
echo "Press Ctrl+C to stop."

SSH_OPTS=(
    -N
    -p "${SSH_PORT}"
    -o ServerAliveInterval=30
    -o ServerAliveCountMax=3
    -o ExitOnForwardFailure=yes
    -L "127.0.0.1:${LOCAL_OLLAMA_PORT}:127.0.0.1:11434"
    -L "127.0.0.1:${LOCAL_MONITOR_PORT}:127.0.0.1:11435"
)

if command -v autossh >/dev/null 2>&1; then
    exec autossh -M 0 "${SSH_OPTS[@]}" "${HPC_TARGET}"
fi

while true; do
    ssh "${SSH_OPTS[@]}" "${HPC_TARGET}" || true
    echo "[$(date '+%H:%M:%S')] Tunnel disconnected. Reconnecting in 5s..."
    sleep 5
done
