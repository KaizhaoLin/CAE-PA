#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
usage() {
    echo "Usage: $0 BACKBONE DATASET METHOD [--ir 100] --data-root PATH [run.py options]"
    echo "Backbones: bclstm, dialoguernn, mmgcn; datasets: iemocap, meld."
    echo "METHOD matches configs/BACKBONE_DATASET_METHOD.json; default seed is 42."
    echo "Examples: caepa, fixed, linear, raw_expansion, cae_only, pa_only, raw_pa, cae_jitter, fasa (use --fasa-weight 0.03)."
}
if [[ ${1:-} == --help || ${1:-} == -h ]]; then usage; exit 0; fi
if (( $# < 3 )); then usage >&2; exit 2; fi
backbone="$(printf "%s" "$1" | tr "[:upper:]" "[:lower:]")"
dataset="$(printf "%s" "$2" | tr "[:upper:]" "[:lower:]")"
method="$(printf "%s" "$3" | tr "[:upper:]" "[:lower:]")"
shift 3
case "$backbone" in bclstm|dialoguernn|mmgcn) ;; *) echo "Unknown backbone: $backbone" >&2; exit 2;; esac
case "$dataset" in iemocap|meld) ;; *) echo "Unknown dataset: $dataset" >&2; exit 2;; esac
case "$method" in full|cae-pa) method=caepa;; cae|cae-only) method=cae_only;; pa|pa-only) method=pa_only;; la) method=logit_adjustment;; bsce) method=balanced_softmax;; cb-focal) method=cb_focal;; focal) method=class_weighted_focal;; esac
if [[ ! "$method" =~ ^[a-z0-9_]+([.][0-9]+)?$ ]]; then echo "Invalid method: $method" >&2; exit 2; fi
ir=100
ir_explicit=false
forward=()
while (( $# )); do
    case "$1" in
        --ir)
            if (( $# < 2 )); then echo "--ir requires a value" >&2; exit 2; fi
            ir="$2"; ir_explicit=true; shift 2;;
        --ir=*) ir="${1#*=}"; ir_explicit=true; shift;;
        --config|--config=*) echo "Select the method here; use scripts/run.sh for a custom --config." >&2; exit 2;;
        *) forward+=("$1"); shift;;
    esac
done
# Keep previously supported FASA method aliases while using one configuration.
case "$method" in
    fasa_weight0.03|fasa_weight0.1|fasa_weight0.3)
        forward=(--fasa-weight "${method#fasa_weight}" "${forward[@]}")
        method=fasa;;
esac
if [[ "$dataset" == iemocap ]]; then
    case "$ir" in 10|10.0|ir10) ir=10;; 50|50.0|ir50) ir=50;; 100|100.0|ir100) ir=100;; *) echo "Available IEMOCAP IR settings: 10, 50, 100 (method availability varies)." >&2; exit 2;; esac
    case "$method" in
        cae_only|pa_only|raw_expansion)
            if [[ "$ir" != 100 ]]; then echo "$method is provided at IR100 only." >&2; exit 2; fi;;
    esac
    forward=(--ir "$ir" "${forward[@]}")
elif [[ "$ir_explicit" == true ]]; then
    echo "--ir applies only to IEMOCAP; MELD uses its natural distribution." >&2; exit 2
fi
config="$PROJECT_DIR/configs/${backbone}_${dataset}_${method}.json"
if [[ ! -f "$config" ]]; then echo "Configuration not available: $config" >&2; exit 2; fi
exec bash "$PROJECT_DIR/scripts/run.sh" --config "$config" "${forward[@]}"
