#!/usr/bin/env bash
# Full Qwen3.5-2B rung. Reuse APEX's CUDA-compatible Python environment.
set -euo pipefail
umask 077

usage() {
    printf '%s\n' 'Usage: bash run_apex_2b.sh' \
        'Trains three 2B seeds, evaluates on Appendix K, and publishes to the configured private HF dataset.' \
        'Activate the APEX CUDA Python environment first. Set SCALING_OUTPUT_DIR to a persistent path if needed.'
}
if [[ ${1:-} == --help || ${1:-} == -h ]]; then usage; exit 0; fi
if [[ $# -ne 0 ]]; then usage >&2; exit 2; fi
cd "$(dirname "${BASH_SOURCE[0]}")"
plan=configs/scaling/study.apex-2b.json
if [[ ! -r "$plan" ]]; then
    printf 'Missing %s. Use the complete APEX 2B handoff bundle.\n' "$plan" >&2
    exit 2
fi
export PYTHONPATH="$PWD/src"
export HF_HUB_DISABLE_TELEMETRY=1
exec python -u -m em_geometry.scaling.pipeline --size 2 --plan "$plan" \
    --output-root "${SCALING_OUTPUT_DIR:-artifacts/scaling/apex-2b}" --prune-completed-checkpoints
