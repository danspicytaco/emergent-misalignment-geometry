#!/usr/bin/env bash
# Full Qwen3.5-4B rung. Reuse APEX's CUDA-compatible Python environment.
set -euo pipefail
umask 077

usage() {
    printf '%s\n' 'Usage: bash run_apex_4b.sh paged|nvme' \
        'Full SFT, generation, geometry and private publication on one APEX GPU.' \
        'paged: FP32 weights, paged AdamW, fused loss. nvme: ZeRO-3 with NVMe optimiser offload.' \
        'Activate the APEX CUDA environment and set HF_TOKEN and SCALING_OUTPUT_DIR. nvme also needs SCALING_OFFLOAD_DIR.'
}
if [[ ${1:-} == --help || ${1:-} == -h ]]; then usage; exit 0; fi
if [[ $# -ne 1 || ! ${1:-} =~ ^(paged|nvme)$ ]]; then usage >&2; exit 2; fi
if [[ $1 == nvme ]]; then
    : "${SCALING_OFFLOAD_DIR:?Set SCALING_OFFLOAD_DIR to an existing local NVMe directory.}"
fi
cd "$(dirname "${BASH_SOURCE[0]}")"
: "${HF_TOKEN:?Set HF_TOKEN with write access to the configured private HF dataset.}"
: "${SCALING_OUTPUT_DIR:?Set SCALING_OUTPUT_DIR to an absolute path on the persistent APEX volume.}"
if [[ "$SCALING_OUTPUT_DIR" != /* ]]; then
    printf '%s\n' 'SCALING_OUTPUT_DIR must be an absolute path on the persistent APEX volume.' >&2
    exit 2
fi
export PYTHONPATH="$PWD/src"
export HF_HUB_DISABLE_TELEMETRY=1
exec python -u -m em_geometry.scaling.pipeline --size 4 --plan "configs/scaling/study.apex-4b-$1.json" \
    --output-root "$SCALING_OUTPUT_DIR" --prune-completed-checkpoints
