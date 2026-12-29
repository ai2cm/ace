#!/bin/bash
# Atmosphere-only 1994-2023 run over the UFS replay SST and fractions (ace2p5-amip-1994-2023-ufs-sst-sstchannel.yaml), separate-SST-channel atmosphere; all data on weka.
#   TAG=ace2p5cm4era5 CKPT_DS=01M7N75EC6EW8V3P6QAP0YB9GS CKPT_FILE=training_checkpoints/best_inference_ckpt.tar ./launch-1deg-era5-ace2p5-amip-ufs-sst.sh
set -euo pipefail
TAG="${TAG:?checkpoint tag for the job name}"
CKPT_DS="${CKPT_DS:?atmosphere checkpoint dataset}"
CKPT_FILE="${CKPT_FILE:?checkpoint file inside the dataset}"
MIN_RUNTIME="${MIN_RUNTIME:-3h}"
PRIORITY="${PRIORITY:-high}"
CLUSTERS="${CLUSTERS:-ai2/titan ai2/jupiter ai2/ceres}"
REPO_ROOT=$(git rev-parse --show-toplevel)
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SCRIPT_PATH=${SCRIPT_DIR#$REPO_ROOT/}
BEAKER_USERNAME=$(beaker account whoami --format=json | jq -r '.[0].name')
cd "$REPO_ROOT"
PERIOD="${PERIOD:-1994-2023}"   # 1980-2023: the 1980-record twin
JOB="ace-1deg-era5-${TAG}-amip-${PERIOD}-ufs-sst"
out=$(gantry run --name "$JOB" --task-name "$JOB" \
  --description "1deg atmosphere-only ${PERIOD} run over UFS replay SST and fractions of ${CKPT_DS}:${CKPT_FILE}" \
  --beaker-image "$(cat "$REPO_ROOT/latest_deps_only_image.txt")" \
  --workspace ai2/ace --priority "$PRIORITY" --min-runtime "$MIN_RUNTIME" \
  $(for X in $CLUSTERS; do printf -- "--cluster %s " "$X"; done) \
  --weka climate-default:/climate-default \
  --env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  --env WANDB_USERNAME="$BEAKER_USERNAME" --env WANDB_NAME="$JOB" \
  --env WANDB_JOB_TYPE=inference --env WANDB_RUN_GROUP=era5-1deg-ace2p5-amip-co2 \
  --env-secret WANDB_API_KEY=wandb-api-key-ai2cm-sa \
  --dataset "${CKPT_DS}:${CKPT_FILE}:/ckpt.tar" \
  --gpus 1 --shared-memory 100GiB --budget ai2/atec-climate \
  --allow-dirty --system-python --install "pip install --no-deps ." \
  -- python -I -m fme.ace.inference "${SCRIPT_PATH}/${CFG:-ace2p5-amip-${PERIOD}-ufs-sst-sstchannel.yaml}" 2>&1) || true
echo "$out" | grep -qm1 "beaker.org/ex/" && echo "launched $JOB: $(echo "$out" | grep -om1 'https://beaker.org/ex/[A-Z0-9]*')" || { echo "FAILED $JOB: $(echo "$out" | tail -3)"; exit 1; }
