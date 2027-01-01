#!/bin/bash
# Medium-range forecasts of SamudrACE2-Op for 2025 through the coupled evaluator (stores on weka), one job per noise seed.
#   ./launch-eval.sh 1 2 ... 8
set -euo pipefail
CKPT_DS="${CKPT_DS:-01MB2G53XCVM0M41QBTRAPM15X}"
CKPT_FILE="${CKPT_FILE:-training_checkpoints/best_inference_ckpt.tar}"
MIN_RUNTIME="${MIN_RUNTIME:-1h}"
REPO_ROOT=$(git rev-parse --show-toplevel)
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SCRIPT_PATH=${SCRIPT_DIR#$REPO_ROOT/}
U=$(beaker account whoami --format=json | jq -r '.[0].name')
cd "$REPO_ROOT"
git fetch -q origin && [ "$(git rev-parse HEAD)" = "$(git rev-parse '@{u}')" ] || { echo "HEAD is not pushed"; exit 1; }
C="coupled-evaluator-config-glo12-1deg-era5-weather-2025-weekly.yaml"
for K in "$@"; do
  JOB="samudra-glo12-1deg-era5-24h-weather-2025-weekly-n${K}"
  out=$(gantry run --name "$JOB" --task-name "$JOB" \
    --description "SamudrACE2-Op medium-range forecasts, weekly starts of 2025, 15 days, noise seed ${K} (${CKPT_DS}:${CKPT_FILE})" \
    --beaker-image "$(cat "$REPO_ROOT/latest_deps_only_image.txt")" \
    --workspace ai2/ace --priority high --min-runtime "$MIN_RUNTIME" \
    --cluster ai2/titan --cluster ai2/jupiter --cluster ai2/ceres \
    --weka climate-default:/climate-default \
    --env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    --env WANDB_USERNAME="$U" --env WANDB_NAME="$JOB" \
    --env WANDB_JOB_TYPE=inference --env WANDB_RUN_GROUP=samudra-glo12-1deg-era5-weather-2025-2026 \
    --env-secret WANDB_API_KEY=wandb-api-key-ai2cm-sa \
    --dataset "${CKPT_DS}:${CKPT_FILE}:/ckpt.tar" \
    --gpus 1 --shared-memory 200GiB --budget ai2/atec-climate \
    --system-python --install "pip install --no-deps ." \
    -- python -I -m fme.coupled.evaluator "${SCRIPT_PATH}/eval/${C}" --override seed=${K} 2>&1) || true
  echo "$out" | grep -qm1 "beaker.org/ex/" && echo "launched $JOB: $(echo "$out" | grep -om1 'https://beaker.org/ex/[A-Z0-9]*')" || echo "FAILED $JOB: $(echo "$out" | tail -3)"
done
