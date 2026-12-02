#!/bin/bash
# Fully residual ERA5 atmosphere in the 4deg UFS coupled system: alternating coupled fine-tune + evals. Stores are read from weka
# (/climate-default/beaker-datasets/<id>, copies of the Beaker datasets the October runs mounted).
#   STAGE=coupled ARM=fullfield|residall ATMOS_CKPT_DS=<atmosphere fine-tune results ds> ./launch.sh     # 2 GPUs, 12 epochs
#   STAGE=eval ARM=fullfield|residall EVAL=30yr|hindcast CKPT_DS=<coupled results ds> ./launch.sh         # 1 GPU
set -euo pipefail
STAGE="${STAGE:?coupled | eval}"; ARM="${ARM:?fullfield | residall}"
MIN_RUNTIME="${MIN_RUNTIME:-3h}"; PRIORITY="${PRIORITY:-high}"
UFS_STATS_DS="${UFS_STATS_DS:-01M5D5GG2FB3MWWDD5GGSH8QR2}"   # UFS 4deg 2026-10-06 stats
OCEAN_CKPT_DS="${OCEAN_CKPT_DS:-01M60MMCGTHQSKGH8HZKD4WR44}"  # samudra-ufs4deg-pvs-ftcm4 (CM4 pretrain then UFS fine-tune), the ocean of the October coupled run
CKPT_FILE="${CKPT_FILE:-training_checkpoints/best_inference_ckpt.tar}"
REPO_ROOT=$(git rev-parse --show-toplevel)
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SCRIPT_PATH=${SCRIPT_DIR#$REPO_ROOT/}
BEAKER_USERNAME=$(beaker account whoami --format=json | jq -r '.[0].name')
cd "$REPO_ROOT"
case "$STAGE" in
  coupled)
    JOB="samudra-ufs4deg-era5-${ARM}-ace-coupledft-spb"; DESC="alternating coupled FT of the pvs ftcm4 UFS 4deg ocean with the ${ARM} 4deg ERA5 ACE2S (UFS split)"
    GPUS=2; SHM=200GiB; GROUP=samudra-ufs4deg-era5-coupled-ft; TYPE=training
    MOUNTS=(--dataset "${UFS_STATS_DS}:/ocean_stats" --dataset "${OCEAN_CKPT_DS}:training_checkpoints/best_inference_ckpt.tar:/ocean_ckpt.tar"
            --dataset "${ATMOS_CKPT_DS:?atmosphere results dataset}:${ATMOS_CKPT_FILE:-training_checkpoints/best_inference_ckpt.tar}:/atmos_ckpt.tar")
    CMD=(torchrun --nproc_per_node=2 -m fme.coupled.train "${SCRIPT_PATH}/${ARM}-era5-coupledft-spb.yaml") ;;
  eval)
    EVAL="${EVAL:?30yr | hindcast}"; MIN_RUNTIME="${MIN_RUNTIME_EVAL:-1h}"
    case "$EVAL" in 30yr) CFG=eval-30yr-1994-singleckpt.yaml ;; hindcast) CFG=eval-hindcast-2002-2011-singleckpt.yaml ;; *) echo "EVAL must be 30yr or hindcast"; exit 1 ;; esac
    JOB="samudra-ufs4deg-era5-${ARM}-ace-coupled-${EVAL}"; DESC="coupled evaluator ${EVAL}, ${ARM} 4deg ERA5 ACE2S + pvs ftcm4 ocean after alternating coupled FT"
    GPUS=1; SHM=100GiB; GROUP=samudra-ufs4deg-era5-coupled; TYPE=inference
    MOUNTS=(--dataset "${CKPT_DS:?coupled FT results dataset}:${CKPT_FILE}:/ckpt.tar")
    CMD=(python -I -m fme.coupled.evaluator "${SCRIPT_PATH}/${CFG}") ;;
  *) echo "unknown STAGE $STAGE"; exit 1 ;;
esac
out=$(gantry run --name "$JOB" --task-name "$JOB" --description "$DESC" \
  --beaker-image "$(cat "$REPO_ROOT/latest_deps_only_image.txt")" \
  --workspace ai2/ace --priority "$PRIORITY" --min-runtime "$MIN_RUNTIME" \
  --cluster ai2/ceres --cluster ai2/jupiter --cluster ai2/titan \
  --weka climate-default:/climate-default \
  --env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True --env FME_COLLECTIVE_TIMEOUT_MINUTES=120 \
  --env WANDB_USERNAME="$BEAKER_USERNAME" --env WANDB_NAME="$JOB" --env WANDB_JOB_TYPE="$TYPE" --env WANDB_RUN_GROUP="$GROUP" \
  --env-secret WANDB_API_KEY=wandb-api-key-ai2cm-sa \
  "${MOUNTS[@]}" \
  --gpus "$GPUS" --shared-memory "$SHM" --budget ai2/atec-climate \
  --allow-dirty --system-python --install "pip install --no-deps ." \
  -- "${CMD[@]}" 2>&1) || true
echo "$out" | grep -qm1 "beaker.org/ex/" && echo "launched $JOB: $(echo "$out" | grep -om1 'https://beaker.org/ex/[A-Z0-9]*')" || { echo "FAILED $JOB: $(echo "$out" | tail -3)"; exit 1; }
