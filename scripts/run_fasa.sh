#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ ${1:-} == --help || ${1:-} == -h ]]; then echo "Usage: $0 meld WEIGHT --data-root PATH [other options]"; echo "Weights: 0.03, 0.1, 0.3."; exit 0; fi
if (( $# < 2 )); then echo "Usage: $0 meld WEIGHT --data-root PATH [other options]" >&2; exit 2; fi
dataset="$1"; weight="$2"; shift 2
if [[ "${dataset,,}" != meld ]]; then echo "This script provides the reported MELD experiments only." >&2; exit 2; fi
case "$weight" in 0.03|0.1|0.3) ;; *) echo "Available FASA weights: 0.03, 0.1, 0.3" >&2; exit 2;; esac
for arg in "$@"; do case "$arg" in --fasa-weight|--fasa-weight=*) echo "Pass the FASA weight as the second argument." >&2; exit 2;; esac; done
exec bash "$PROJECT_DIR/scripts/train_bclstm.sh" "$dataset" fasa --fasa-weight "$weight" "$@"
