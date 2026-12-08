#!/bin/bash
# 1deg GLO12 + ERA5 coupled fine-tune of the UFS-trained joint model (config from make_config.py). 8 GPUs, one sample per GPU.
#   VARIANT=<tag> OCEAN_STATS_DS=<GLO12 1deg stats> ./launch.sh
#   EXISTING_RESULTS_DS=<results dataset> VARIANT=<tag> ./launch.sh   # continue a previous submission (the -resume config)
# The ocean and fraction stores are read from weka (/climate-default); see make_config.py for their names.
set -euo pipefail
VARIANT="${VARIANT:?set VARIANT to a tag written by make_config.py}"
OCEAN_STATS_DS="${OCEAN_STATS_DS:?set OCEAN_STATS_DS to the GLO12 1deg stats dataset (build_glo12_cm4vars_store.py)}"
OCEAN_DS="${OCEAN_DS:-01M99K9FPZ108SSPAJ3PD4GE5B}"                 # ocean lifted from the joint seed-0 coupled ckpt 01M8TG4SQ73SG7TC6E54Q6QA3P
OCEAN_CKPT="${OCEAN_CKPT:-training_checkpoints/best_inference_ckpt.tar}"
ATMOS_DS="${ATMOS_DS:-01M99KJYFD62Z31JNNFPVHD3BJ}"                 # atmosphere lifted from the same checkpoint
ATMOS_CKPT="${ATMOS_CKPT:-training_checkpoints/best_inference_ckpt.tar}"
ATMOS_STATS_DS="${ATMOS_STATS_DS:-01KXNT0RA6VX2YTZ8WJ936Q5RS:coupled_atmosphere}"   # CM4 stats: this atmosphere's own normalization
N_GPUS="${N_GPUS:-8}"
PRIORITY="${PRIORITY:-high}"
MIN_RUNTIME="${MIN_RUNTIME:-6h}"
CLUSTERS="${CLUSTERS:-ai2/titan ai2/jupiter ai2/ceres}"
REPO_ROOT=$(git rev-parse --show-toplevel)
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SCRIPT_PATH=${SCRIPT_DIR#$REPO_ROOT/}
BEAKER_USERNAME=$(beaker account whoami --format=json | jq -r '.[0].name')
cd "$REPO_ROOT"
git fetch -q origin 2>/dev/null || true
git branch -r --contains HEAD 2>/dev/null | grep -q origin/ || { echo "HEAD is not pushed; the job would check out a missing ref"; exit 1; }
JOB="samudra-glo12-1deg-era5-ace2p5cm4-jointpairs-ftjoint-o3e5-a3e6-${VARIANT}${TAG:+-$TAG}"
CFG="${SCRIPT_PATH}/glo12-1deg-era5-ace2p5cm4-jointpairs-ftjoint-o3e5-a3e6-${VARIANT}${EXISTING_RESULTS_DS:+-resume}.yaml"
[ -f "$CFG" ] || { echo "no config $CFG"; exit 1; }
out=$(gantry run --name "$JOB" --task-name "$JOB" \
  --description "1deg GLO12 + ERA5 coupled FT (joint stage o3e5-a3e6, ${VARIANT}) of the UFS-trained joint seed-0 model; atmosphere ${ATMOS_DS}, ocean ${OCEAN_DS}" \
  --beaker-image "$(cat "$REPO_ROOT/latest_deps_only_image.txt")" \
  --workspace ai2/ace --priority "$PRIORITY" --min-runtime "$MIN_RUNTIME" \
  $(for C in $CLUSTERS; do printf -- "--cluster %s " "$C"; done) \
  --weka climate-default:/climate-default \
  --env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  --env FME_COLLECTIVE_TIMEOUT_MINUTES=120 \
  --env WANDB_USERNAME="$BEAKER_USERNAME" --env WANDB_NAME="$JOB" \
  --env WANDB_JOB_TYPE=training --env WANDB_RUN_GROUP=samudra-glo12-1deg-era5-coupled-ft \
  --env-secret WANDB_API_KEY=wandb-api-key-ai2cm-sa \
  --dataset "${OCEAN_STATS_DS}:/ocean_stats" \
  --dataset "${ATMOS_STATS_DS}:/atmos_stats" \
  --dataset "${OCEAN_DS}:${OCEAN_CKPT}:/ocean_ckpt.tar" \
  --dataset "${ATMOS_DS}:${ATMOS_CKPT}:/atmos_ckpt.tar" \
  ${EXISTING_RESULTS_DS:+--dataset "${EXISTING_RESULTS_DS}:/existing-results"} \
  --gpus "$N_GPUS" --shared-memory 840GiB --budget ai2/atec-climate \
  --allow-dirty --system-python --install "pip install --no-deps ." \
  -- torchrun --nproc_per_node="${N_GPUS}" -m fme.coupled.train "${CFG}" 2>&1) || true
echo "$out" | grep -qm1 "beaker.org/ex/" && echo "launched $JOB: $(echo "$out" | grep -om1 'https://beaker.org/ex/[A-Z0-9]*')" || { echo "FAILED $JOB: $(echo "$out" | tail -3)"; exit 1; }
