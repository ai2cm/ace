#!/bin/bash
# Atmosphere-only evaluator of an atmosphere lifted from a coupled checkpoint, saving tropical-cyclone tracker fields.
#   CKPT_DS=<lifted atmosphere dataset> NAME=<label> CFG=ace-evaluator-atmosonly-1980-tc-co2fix2015.yaml ./launch-atmos-tc.sh
set -euo pipefail
CKPT_DS="${CKPT_DS:?lifted atmosphere checkpoint dataset}"
CKPT_FILE="${CKPT_FILE:-ckpt.tar}"
NAME="${NAME:?job label}"
CFG="${CFG:?config file in this directory}"
MIN_RUNTIME="${MIN_RUNTIME:-6h}"
PRIORITY="${PRIORITY:-high}"
CLUSTERS="${CLUSTERS:-ai2/titan ai2/jupiter ai2/ceres}"
REPO_ROOT=$(git rev-parse --show-toplevel)
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SCRIPT_PATH=${SCRIPT_DIR#$REPO_ROOT/}
BEAKER_USERNAME=$(beaker account whoami --format=json | jq -r '.[0].name')
cd "$REPO_ROOT"
JOB="samudra-ufs1deg-era5-${NAME}-${CFG%.yaml}"
JOB=${JOB/ace-evaluator-/}
out=$(gantry run --name "$JOB" --task-name "$JOB" \
  --description "1deg UFS + ERA5 atmosphere-only evaluator (${CFG}) of ${CKPT_DS}:${CKPT_FILE}" \
  --beaker-image "$(cat "$REPO_ROOT/latest_deps_only_image.txt")" \
  --workspace ai2/ace --priority "$PRIORITY" --min-runtime "$MIN_RUNTIME" \
  $(for X in $CLUSTERS; do printf -- "--cluster %s " "$X"; done) \
  --weka climate-default:/climate-default \
  --env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  --env WANDB_USERNAME="$BEAKER_USERNAME" --env WANDB_NAME="$JOB" \
  --env WANDB_JOB_TYPE=inference --env WANDB_RUN_GROUP=samudra-ufs1deg-era5-atmos-only-eval \
  --env-secret WANDB_API_KEY=wandb-api-key-ai2cm-sa \
  --dataset "${CKPT_DS}:${CKPT_FILE}:/ckpt.tar" \
  --gpus 1 --shared-memory 200GiB --budget ai2/atec-climate \
  --system-python --install "pip install --no-deps ." \
  -- python -I -m fme.ace.evaluator "${SCRIPT_PATH}/${CFG}" 2>&1) || true
echo "$out" | grep -qm1 "beaker.org/ex/" && echo "launched $JOB: $(echo "$out" | grep -om1 'https://beaker.org/ex/[A-Z0-9]*')" || { echo "FAILED $JOB: $(echo "$out" | tail -3)"; exit 1; }
