#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    echo "Usage: $0 meld METHOD --data-root PATH [--seed N] [run.py options]"
    echo "Methods match configs/dialoguernn_meld_METHOD.json."
    echo "Use --dry-run to inspect the configuration and command without training."
    exit 0
fi
exec bash "$PROJECT_DIR/scripts/train.sh" dialoguernn "$@"
