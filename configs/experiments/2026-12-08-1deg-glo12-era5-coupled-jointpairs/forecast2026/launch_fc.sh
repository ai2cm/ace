#!/bin/bash
# One fme.coupled.inference job per 2026 start from the IC bundle dataset.
#   IC_DS=<bundle ds> CKPT_DS=<fine-tune results ds> ./launch_fc.sh 2026-01-03 2026-02-02 ...
set -euo pipefail
export PATH=/home/troya/miniconda3/envs/fme/bin:$PATH
IC_DS="${IC_DS:?}"; CKPT_DS="${CKPT_DS:?}"
CKPT_FILE="${CKPT_FILE:-training_checkpoints/best_inference_ckpt.tar}"
MIN_RUNTIME="${MIN_RUNTIME:-3h}"
cd "${REPO:-/home/troya/ace-ufs-jointpairs}"
git fetch -q origin && git branch -r --contains HEAD | grep -q origin/ || { echo "HEAD not pushed"; exit 1; }
U=$(beaker account whoami --format=json | jq -r '.[0].name')
for D in "$@"; do
  JOB="samudra-glo12-1deg-era5-forecast-${D}${SUFFIX:-}"
  out=$(gantry run --name "$JOB" --task-name "$JOB" \
    --description "1deg SamudrACE GLO12+ERA5 forecast${SUFFIX:-} from ${D} (${CKPT_DS}:${CKPT_FILE})" \
    --beaker-image "$(cat latest_deps_only_image.txt)" \
    --workspace ai2/ace --priority high --min-runtime "$MIN_RUNTIME" \
    --cluster ai2/ceres --cluster ai2/jupiter --cluster ai2/titan \
    --env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    --env WANDB_USERNAME="$U" --env WANDB_NAME="$JOB" \
    --env WANDB_JOB_TYPE=inference --env WANDB_RUN_GROUP=samudra-glo12-1deg-era5-forecast-2026 \
    --env-secret WANDB_API_KEY=wandb-api-key-ai2cm-sa \
    --dataset "${CKPT_DS}:${CKPT_FILE}:/ckpt.tar" --dataset "${IC_DS}:/ic" \
    --gpus 1 --shared-memory 200GiB --budget ai2/atec-climate \
    --system-python --install "pip install --no-deps ." \
    -- python -I -m fme.coupled.inference "/ic/config_${D}.yaml" ${OVERRIDE:+--override $OVERRIDE} 2>&1) || true
  echo "$out" | grep -qm1 "beaker.org/ex/" && echo "launched $JOB: $(echo "$out" | grep -om1 'https://beaker.org/ex/[A-Z0-9]*')" || echo "FAILED $JOB: $(echo "$out" | tail -3)"
done
