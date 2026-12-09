#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ ${1:-} == --help || ${1:-} == -h ]]; then echo "Usage: $0 DATASET --data-root PATH [other options]"; echo "IEMOCAP: bc-LSTM Fixed/Raw/CAE-PA. MELD additionally runs DialogueRNN and MMGCN Linear/Fixed/CAE-PA."; echo "For MMGCN, supply --metadata PATH if metadata is not in data/MELD_metadata."; exit 0; fi
if (( $# < 1 )); then echo "Usage: $0 DATASET --data-root PATH [other options]" >&2; exit 2; fi
dataset="$(printf "%s" "$1" | tr "[:upper:]" "[:lower:]")"; shift
for arg in "$@"; do
    case "$arg" in --output|--output=*|--evaluate|--evaluate=*) echo "This script starts multiple training runs; use train.sh for --output or --evaluate." >&2; exit 2;; esac
done
jobs=("bclstm fixed" "bclstm raw_expansion" "bclstm caepa")
case "$dataset" in meld) jobs+=("dialoguernn linear" "dialoguernn fixed" "dialoguernn caepa" "mmgcn linear" "mmgcn fixed" "mmgcn caepa");; iemocap) ;; *) echo "Unknown dataset: $dataset" >&2; exit 2;; esac
for job in "${jobs[@]}"; do
    read -r backbone method <<< "$job"
    bash "$PROJECT_DIR/scripts/train.sh" "$backbone" "$dataset" "$method" "$@" --dry-run >/dev/null
done
for job in "${jobs[@]}"; do
    read -r backbone method <<< "$job"
    bash "$PROJECT_DIR/scripts/train.sh" "$backbone" "$dataset" "$method" "$@"
done
