#!/bin/bash
# Snow hindcasts of the ERA5 land-snow atmosphere with the UFS 1deg ocean, 1 GPU per job
# (12 monthly starts of one year, 185 days).
#   ARM=coupled|coupledhyb|ufsfrac|hybfrac|native YEARS="2002 2003" SEEDS="1 2 3" ./launch-snow-hindcast.sh
# coupled needs OCEAN_DS (an ocean-only checkpoint lifted from a coupled fine-tune).
set -euo pipefail
ARM="${ARM:?coupled, coupledhyb, ufsfrac, hybfrac or native}"
YEARS="${YEARS:-2002 2003 2004 2005 2006 2007 2008 2009 2010}"
SEEDS="${SEEDS:-1 2 3}"
ATMOS_DS="${ATMOS_DS:-01M37GMA67V8201AN8NVASX7ZP}"
ATMOS_CKPT="${ATMOS_CKPT:-training_checkpoints/best_inference_ckpt.tar}"
OCEAN_CKPT="${OCEAN_CKPT:-training_checkpoints/best_inference_ckpt.tar}"
MIN_RUNTIME="${MIN_RUNTIME:-1h}"
PRIORITY="${PRIORITY:-high}"
case "$ARM" in
  coupled|coupledhyb) MODULE=fme.coupled.evaluator; OCEAN_DS="${OCEAN_DS:?lifted ocean checkpoint dataset}" ;;
  ufsfrac|hybfrac|native) MODULE=fme.ace.evaluator; OCEAN_DS="" ;;
  *) echo "unknown ARM $ARM"; exit 1 ;;
esac
REPO_ROOT=$(git rev-parse --show-toplevel)
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SCRIPT_PATH=${SCRIPT_DIR#$REPO_ROOT/}
BEAKER_USERNAME=$(beaker account whoami --format=json | jq -r '.[0].name')
cd "$REPO_ROOT"
for Y in $YEARS; do for S in $SEEDS; do
  JOB="samudra-ufs1deg-era5snow-${ARM}-hindcast-${Y}-s${S}"
  CFG="snow-hindcast-${ARM}-${Y}-seed${S}.yaml"
  out=$(gantry run --name "$JOB" --task-name "$JOB" \
    --description "ERA5 land-snow atmosphere ${ATMOS_DS} + UFS 1deg ocean, ${ARM} snow hindcasts ${Y}, seed ${S}" \
    --beaker-image "$(cat "$REPO_ROOT/latest_deps_only_image.txt")" \
    --workspace ai2/ace --priority "$PRIORITY" --min-runtime "$MIN_RUNTIME" \
    --cluster ai2/ceres --cluster ai2/jupiter --cluster ai2/titan \
    --weka climate-default:/climate-default \
    --env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    --env WANDB_USERNAME="$BEAKER_USERNAME" --env WANDB_NAME="$JOB" \
    --env WANDB_JOB_TYPE=inference --env WANDB_RUN_GROUP=samudra-ufs1deg-era5snow-hindcast \
    --env-secret WANDB_API_KEY=wandb-api-key-ai2cm-sa \
    --dataset "${ATMOS_DS}:${ATMOS_CKPT}:/atmos_ckpt.tar" \
    $([ -n "$OCEAN_DS" ] && printf -- "--dataset %s:%s:/ocean_ckpt.tar " "$OCEAN_DS" "$OCEAN_CKPT") \
    --gpus 1 --shared-memory 100GiB --budget ai2/atec-climate \
    --allow-dirty --system-python --install "pip install --no-deps ." \
    -- python -I -m "$MODULE" "${SCRIPT_PATH}/eval/${CFG}" 2>&1) || true
  if echo "$out" | grep -qm1 "beaker.org/ex/"; then
    echo "launched $JOB $(echo "$out" | grep -om1 'https://beaker.org/ex/[A-Z0-9]*')"
  else
    echo "FAILED $JOB: $(echo "$out" | tail -3)"; exit 1
  fi
done; done
