#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ ${1:-} == --help || ${1:-} == -h ]]; then echo "Usage: $0 IR|meld --data-root PATH [other options]"; echo "IEMOCAP IR10/50/100: Fixed, four long-tail losses, CAE-PA. MELD: four long-tail losses."; exit 0; fi
if (( $# < 1 )); then echo "Usage: $0 IR|meld --data-root PATH [other options]" >&2; exit 2; fi
setting="$1"; shift
if [[ "${setting,,}" == meld ]]; then
    dataset=meld
    methods=(logit_adjustment balanced_softmax cb_focal class_weighted_focal)
    ir_args=()
else
    dataset=iemocap
    methods=(fixed logit_adjustment balanced_softmax cb_focal class_weighted_focal caepa)
    ir_args=(--ir "$setting")
fi
for arg in "$@"; do
    case "$arg" in --output|--output=*|--evaluate|--evaluate=*) echo "This script starts multiple training runs; use train.sh for --output or --evaluate." >&2; exit 2;; esac
done
for arg in "$@"; do case "$arg" in --ir|--ir=*) echo "Pass IR or meld as the first argument." >&2; exit 2;; esac; done
for method in "${methods[@]}"; do
    bash "$PROJECT_DIR/scripts/train_bclstm.sh" "$dataset" "$method" "${ir_args[@]}" "$@" --dry-run >/dev/null
done
for method in "${methods[@]}"; do
    bash "$PROJECT_DIR/scripts/train_bclstm.sh" "$dataset" "$method" "${ir_args[@]}" "$@"
done
