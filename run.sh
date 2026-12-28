#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")" && pwd)"
action=infer
case "${1:-}" in train|infer) action=$1; shift ;; esac
model="${1:-}"
case "$model" in ""|-h|--help) echo 'Usage: ./run.sh {train|infer} MODEL [OPTIONS]'; exit 0 ;; esac
shift
if [[ $action == infer ]]; then
    for arg in "$@"; do
        if [[ $arg == --help || $arg == -h ]]; then exec python3 "$root/infer.py" "$model" "$@"; fi
    done
fi
backend=$(python3 "$root/registry.py" "$model")
export PDMD_WORK="${PDMD_WORK:-$root/.work}"
export PDMD_ACTION="$action" PDMD_MODEL="$model"
exec bash "$root/training/run.sh" "$backend" "$@"
