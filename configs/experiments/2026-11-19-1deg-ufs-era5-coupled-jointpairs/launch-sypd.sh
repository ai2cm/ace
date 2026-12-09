#!/bin/bash
# Throughput benchmark of a 1deg UFS + ERA5 coupled checkpoint: fme.coupled.inference, every output off (configs in ./sypd).
#   CKPT_DS=<results ds> FRAC_DS=<fraction store> NAME=<label> CLUSTERS=ai2/jupiter MIN_RUNTIME=1h ./launch-sypd.sh
set -euo pipefail
CKPT_DS="${CKPT_DS:?coupled fine-tune results dataset}"
CKPT_FILE="${CKPT_FILE:-training_checkpoints/best_inference_ckpt.tar}"
NAME="${NAME:?job label, e.g. ace2s6h-fto-then-ftalt}"
FRAC_DS="${FRAC_DS:?surface-fraction store dataset}"
FRAC_ZARR=2026-11-05-era5-1deg-6h-ufs-coupled-fractions-1994-2023.zarr
CFG="${CFG:-coupled-inference-config-ufs1deg-era5-sypd-1994-10yr.yaml}"
HINDCAST_YEARS="${HINDCAST_YEARS:-}"
CFG_SUFFIX="${CFG_SUFFIX:-}"   # e.g. -nocorr: hindcast configs coupled-evaluator-config-...-hindcast-<Y>-singleckpt${CFG_SUFFIX}.yaml
MIN_RUNTIME="${MIN_RUNTIME:-6h}"
PRIORITY="${PRIORITY:-high}"
CLUSTERS="${CLUSTERS:-ai2/titan ai2/jupiter ai2/ceres}"
REPO_ROOT=$(git rev-parse --show-toplevel)
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SCRIPT_PATH=${SCRIPT_DIR#$REPO_ROOT/}
BEAKER_USERNAME=$(beaker account whoami --format=json | jq -r '.[0].name')
cd "$REPO_ROOT"
launch() {  # job name, config file
  local JOB=$1 C=$2
  out=$(gantry run --name "$JOB" --task-name "$JOB" \
    --description "1deg UFS + ERA5 coupled inference throughput benchmark (${C}) of ${CKPT_DS}:${CKPT_FILE}" \
    --beaker-image "$(cat "$REPO_ROOT/latest_deps_only_image.txt")" \
    --workspace ai2/ace --priority "$PRIORITY" --min-runtime "$MIN_RUNTIME" \
    $(for X in $CLUSTERS; do printf -- "--cluster %s " "$X"; done) \
    --weka climate-default:/climate-default \
    --env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    --env WANDB_USERNAME="$BEAKER_USERNAME" --env WANDB_NAME="$JOB" \
    --env WANDB_JOB_TYPE=inference --env WANDB_RUN_GROUP=samudra-ufs1deg-era5-coupled-sypd \
    --env-secret WANDB_API_KEY=wandb-api-key-ai2cm-sa \
    --dataset "${CKPT_DS}:${CKPT_FILE}:/ckpt.tar" \
    --dataset "${FRAC_DS}:/era5frac/${FRAC_ZARR}" \
    --gpus 1 --shared-memory 200GiB --budget ai2/atec-climate \
    --allow-dirty --system-python --install "pip install --no-deps ." \
    -- python -I -m fme.coupled.inference "${SCRIPT_PATH}/sypd/${C}" 2>&1) || true
  echo "$out" | grep -qm1 "beaker.org/ex/" && echo "launched $JOB: $(echo "$out" | grep -om1 'https://beaker.org/ex/[A-Z0-9]*')" || { echo "FAILED $JOB: $(echo "$out" | tail -3)"; return 1; }
}
launch "samudra-ufs1deg-era5-${NAME}-sypd-${RUN_LABEL:-1994-10yr}" "$CFG"
