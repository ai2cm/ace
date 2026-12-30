#!/bin/bash
# Coupled evaluator suite for a 1deg GLO12 + ERA5 fine-tune checkpoint of the 24-hour-ocean model (configs in ./eval, stores on weka).
#   CKPT_DS=<results ds> NAME=<label> ./launch-eval.sh [tag ...]     # default: every config in ./eval
set -euo pipefail
CKPT_DS="${CKPT_DS:?coupled fine-tune results dataset}"
CKPT_FILE="${CKPT_FILE:-training_checkpoints/best_inference_ckpt.tar}"
NAME="${NAME:?job label}"
MIN_RUNTIME="${MIN_RUNTIME:-1h}"
PRIORITY="${PRIORITY:-high}"
CLUSTERS="${CLUSTERS:-ai2/titan ai2/jupiter ai2/ceres}"
TAGS=("$@")
[ ${#TAGS[@]} -eq 0 ] && mapfile -t TAGS < <(ls "$(dirname "${BASH_SOURCE[0]}")"/eval | sed -e "s/^coupled-evaluator-config-glo12-1deg-era5-//" -e "s/\.yaml$//")
REPO_ROOT=$(git rev-parse --show-toplevel)
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SCRIPT_PATH=${SCRIPT_DIR#$REPO_ROOT/}
BEAKER_USERNAME=$(beaker account whoami --format=json | jq -r '.[0].name')
cd "$REPO_ROOT"
git fetch -q origin && [ "$(git rev-parse HEAD)" = "$(git rev-parse '@{u}')" ] || { echo "HEAD is not pushed"; exit 1; }
for TAG in "${TAGS[@]}"; do
  C="coupled-evaluator-config-glo12-1deg-era5-${TAG}.yaml"
  JOB="samudra-glo12-1deg-era5-${NAME}-${TAG}"
  out=$(gantry run --name "$JOB" --task-name "$JOB" \
    --description "1deg GLO12 + ERA5 coupled evaluator (${C}) of ${CKPT_DS}:${CKPT_FILE}" \
    --beaker-image "$(cat "$REPO_ROOT/latest_deps_only_image.txt")" \
    --workspace ai2/ace --priority "$PRIORITY" --min-runtime "$MIN_RUNTIME" \
    $(for X in $CLUSTERS; do printf -- "--cluster %s " "$X"; done) \
    --weka climate-default:/climate-default \
    --env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    --env WANDB_USERNAME="$BEAKER_USERNAME" --env WANDB_NAME="$JOB" \
    --env WANDB_JOB_TYPE=inference --env WANDB_RUN_GROUP=samudra-glo12-1deg-era5-coupled-eval \
    --env-secret WANDB_API_KEY=wandb-api-key-ai2cm-sa \
    --dataset "${CKPT_DS}:${CKPT_FILE}:/ckpt.tar" \
    --gpus 1 --shared-memory 200GiB --budget ai2/atec-climate \
    --system-python --install "pip install --no-deps ." \
    -- python -I -m fme.coupled.evaluator "${SCRIPT_PATH}/eval/${C}" 2>&1) || true
  echo "$out" | grep -qm1 "beaker.org/ex/" && echo "launched $JOB: $(echo "$out" | grep -om1 'https://beaker.org/ex/[A-Z0-9]*')" || echo "FAILED $JOB: $(echo "$out" | tail -3)"
done
