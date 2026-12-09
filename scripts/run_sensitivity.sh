#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ ${1:-} == --help || ${1:-} == -h ]]; then echo "Usage: $0 alpha|tau --data-root PATH [other options]"; echo "Runs the MELD bc-LSTM sensitivity sweep."; exit 0; fi
if (( $# < 1 )); then echo "Usage: $0 alpha|tau --data-root PATH [other options]" >&2; exit 2; fi
parameter="$1"; shift
for arg in "$@"; do
    case "$arg" in --output|--output=*|--evaluate|--evaluate=*) echo "This script starts multiple training runs; use train.sh for --output or --evaluate." >&2; exit 2;; esac
done
case "$parameter" in alpha) values=(0 0.01 0.05 0.10 0.20);; tau) values=(0 0.2 0.4 0.6 0.8 1.0);; *) echo "Parameter must be alpha or tau." >&2; exit 2;; esac
for arg in "$@"; do case "$arg" in "--$parameter"|"--$parameter="*) echo "The sweep sets --$parameter; omit that override." >&2; exit 2;; esac; done
for value in "${values[@]}"; do
    bash "$PROJECT_DIR/scripts/train_bclstm.sh" meld caepa "--$parameter" "$value" "$@" --dry-run >/dev/null
done
for value in "${values[@]}"; do
    bash "$PROJECT_DIR/scripts/train_bclstm.sh" meld caepa "--$parameter" "$value" "$@"
done
