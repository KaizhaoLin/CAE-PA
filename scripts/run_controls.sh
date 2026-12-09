#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ ${1:-} == --help || ${1:-} == -h ]]; then echo "Usage: $0 meld CONTROL --data-root PATH [other options]"; echo "Controls: oversampling, jitter, weight_only, raw_pa, prototype."; exit 0; fi
if (( $# < 2 )); then echo "Usage: $0 meld CONTROL --data-root PATH [other options]" >&2; exit 2; fi
dataset="$1"; method="$2"; shift 2
if [[ "${dataset,,}" != meld ]]; then echo "This script provides the reported MELD experiments only." >&2; exit 2; fi
case "$method" in oversample|oversampling) method=cae_oversampling;; jitter) method=cae_jitter;; weight_only|weight-only) method=cae_weight_only;; prototype|caepa) method=caepa;; raw_pa|cae_jitter|cae_oversampling|cae_weight_only) ;; *) echo "Unknown control: $method" >&2; exit 2;; esac
exec bash "$PROJECT_DIR/scripts/train_bclstm.sh" "$dataset" "$method" "$@"
