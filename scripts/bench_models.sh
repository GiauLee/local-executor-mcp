#!/usr/bin/env bash
# Thin wrapper around bench_models.py. Extra args are passed through, e.g.:
#   scripts/bench_models.sh --reps 2 --label after
# Env: BENCH_OUT_DIR, BENCH_TMP_DIR, OLLAMA_BASE_URL, LOCAL_EXECUTOR_BACKEND
set -euo pipefail
umask 077
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export LOCAL_EXECUTOR_BACKEND="${LOCAL_EXECUTOR_BACKEND:-ollama}"
export OLLAMA_BASE_URL="${OLLAMA_BASE_URL:-http://127.0.0.1:11434}"
exec python3 "${HERE}/bench_models.py" "$@"
