#!/bin/bash
# ERA5 fine-tune of the CM4 ACE2.5 atmosphere (rs2) with ERA5 statistics and harmonized years (make_config.py).
#   ./launch-atmos-ft.sh        [EXISTING_RESULTS_DS=<results dataset to resume>]
set -euo pipefail
CKPT_DS="${CKPT_DS:-01M776VD0FMXFD6MYN8BVDTM4R}"                         # CM4 ACE2.5 rs2, the uncoupled atmosphere of the SamudrACE2 paper run
CKPT_FILE="${CKPT_FILE:-training_checkpoints/best_inference_ckpt.tar}"
ATMOS_STATS_DS="${ATMOS_STATS_DS:-01MA5CZZ3KGJMCDGZF3D2S5YGM}"            # build_era5_stats.py: Jeremy's ERA5 6-hourly statistics in this network's conventions
N_GPUS="${N_GPUS:-8}"
PRIORITY="${PRIORITY:-high}"
MIN_RUNTIME="${MIN_RUNTIME:-6h}"
CLUSTERS="${CLUSTERS:-ai2/titan ai2/jupiter ai2/ceres}"
CFG_NAME="${CFG_NAME:-ace2p5-rs2-era5-ft-era5stats}"
REPO_ROOT=$(git rev-parse --show-toplevel)
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SCRIPT_PATH=${SCRIPT_DIR#$REPO_ROOT/}
BEAKER_USERNAME=$(beaker account whoami --format=json | jq -r '.[0].name')
cd "$REPO_ROOT"
JOB="ace-1deg-era5-${CFG_NAME}${JOB_SUFFIX:-}"
CFG="${SCRIPT_PATH}/${CFG_NAME}.yaml"
out=$(gantry run --name "$JOB" --task-name "$JOB" \
  --description "CM4 ACE2.5 rs2 (${CKPT_DS}:${CKPT_FILE}) fine-tune on ERA5 1deg 6-hourly with ERA5 statistics ${ATMOS_STATS_DS}; train 1940-1979, 1994-2001, 2012-2021; inline inference 1980-1993 (${CFG})" \
  --beaker-image "$(cat "$REPO_ROOT/latest_deps_only_image.txt")" \
  --workspace ai2/ace --priority "$PRIORITY" --min-runtime "$MIN_RUNTIME" \
  $(for X in $CLUSTERS; do printf -- "--cluster %s " "$X"; done) \
  --weka climate-default:/climate-default \
  --env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  --env FME_COLLECTIVE_TIMEOUT_MINUTES=120 \
  --env WANDB_USERNAME="$BEAKER_USERNAME" --env WANDB_NAME="$JOB" \
  --env WANDB_JOB_TYPE=training --env WANDB_RUN_GROUP=era5-1deg-ace2p5-ft \
  --env-secret WANDB_API_KEY=wandb-api-key-ai2cm-sa \
  --dataset "${ATMOS_STATS_DS}:/atmos_stats" \
  --dataset "${CKPT_DS}:${CKPT_FILE}:/ckpt.tar" \
  ${EXISTING_RESULTS_DS:+--dataset "${EXISTING_RESULTS_DS}:/existing-results"} \
  --gpus "$N_GPUS" --shared-memory 400GiB --budget ai2/atec-climate \
  --allow-dirty --system-python --install "pip install --no-deps ." \
  -- torchrun --nproc_per_node="${N_GPUS}" -m fme.ace.train "${CFG}" ${EXISTING_RESULTS_DS:+--override resume_results.existing_dir=/existing-results resume_results.resume_wandb=true} 2>&1) || true
echo "$out" | grep -qm1 "beaker.org/ex/" && echo "launched $JOB: $(echo "$out" | grep -om1 'https://beaker.org/ex/[A-Z0-9]*')" || { echo "FAILED $JOB: $(echo "$out" | tail -3)"; exit 1; }
