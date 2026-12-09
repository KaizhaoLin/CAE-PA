#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ ${1:-} == --help || ${1:-} == -h ]]; then echo "Usage: $0 DATASET --data-root PATH [--seed N] [run.py options]"; echo "Runs Fixed, Raw Expansion, CAE-only, PA-only, and CAE-PA."; exit 0; fi
if (( $# < 1 )); then echo "Usage: $0 DATASET --data-root PATH [other options]" >&2; exit 2; fi
dataset="$1"; shift
for arg in "$@"; do
    case "$arg" in --output|--output=*|--evaluate|--evaluate=*) echo "This script starts multiple training runs; use train.sh for --output or --evaluate." >&2; exit 2;; esac
done
# Preflight every configuration before starting the first training run.
for method in fixed raw_expansion cae_only pa_only caepa; do
    bash "$PROJECT_DIR/scripts/train_bclstm.sh" "$dataset" "$method" "$@" --dry-run >/dev/null
done
for method in fixed raw_expansion cae_only pa_only caepa; do
    bash "$PROJECT_DIR/scripts/train_bclstm.sh" "$dataset" "$method" "$@"
done
