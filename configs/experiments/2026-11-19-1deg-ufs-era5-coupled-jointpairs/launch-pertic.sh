#!/bin/bash
# Seasonal hindcasts of a 24-hour checkpoint from perturbed ocean initial conditions (configs in ./pertic): fme.coupled.inference.
#   CKPT_DS=<ds> CKPT_FILE=<file> FRAC_DS=<fraction store> IC_DS=<results of launch-pertic-build.sh> NAME=<label> MEMBERS="1 2 3 4 5 6" YEARS="2002 ... 2011" ./launch-pertic.sh
set -euo pipefail
CKPT_DS="${CKPT_DS:?}"; CKPT_FILE="${CKPT_FILE:-training_checkpoints/best_inference_ckpt.tar}"; NAME="${NAME:?}"; FRAC_DS="${FRAC_DS:?}"; IC_DS="${IC_DS:?}"
FRAC_ZARR=2026-11-05-era5-1deg-6h-ufs-coupled-fractions-1994-2023.zarr
MEMBERS="${MEMBERS:-1 2 3 4 5 6}"; YEARS="${YEARS:-2002 2003 2004 2005 2006 2007 2008 2009 2010 2011}"
MIN_RUNTIME="${MIN_RUNTIME:-1h}"; PRIORITY="${PRIORITY:-high}"; CLUSTERS="${CLUSTERS:-ai2/titan ai2/jupiter ai2/ceres}"
REPO_ROOT=$(git rev-parse --show-toplevel); SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); SCRIPT_PATH=${SCRIPT_DIR#$REPO_ROOT/}
BEAKER_USERNAME=$(beaker account whoami --format=json | jq -r '.[0].name')
cd "$REPO_ROOT"
for n in $MEMBERS; do for y in $YEARS; do
  JOB="samudra-ufs1deg-era5-${NAME}-pertic-p${n}-hindcast-${y}"; C="coupled-inference-config-ufs1deg-era5-hindcast-${y}-daily-pertic-p${n}.yaml"
  out=$(gantry run --name "$JOB" --task-name "$JOB" \
    --description "1deg UFS + ERA5 seasonal hindcast ${y} from perturbed ocean initial conditions p${n} (${IC_DS}) of ${CKPT_DS}:${CKPT_FILE}" \
    --beaker-image "$(cat "$REPO_ROOT/latest_deps_only_image.txt")" \
    --workspace ai2/ace --priority "$PRIORITY" --min-runtime "$MIN_RUNTIME" \
    $(for X in $CLUSTERS; do printf -- "--cluster %s " "$X"; done) \
    --weka climate-default:/climate-default \
    --env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    --env WANDB_USERNAME="$BEAKER_USERNAME" --env WANDB_NAME="$JOB" \
    --env WANDB_JOB_TYPE=inference --env WANDB_RUN_GROUP=samudra-ufs1deg-era5-coupled-pertic \
    --env-secret WANDB_API_KEY=wandb-api-key-ai2cm-sa \
    --dataset "${CKPT_DS}:${CKPT_FILE}:/ckpt.tar" \
    --dataset "${FRAC_DS}:/era5frac/${FRAC_ZARR}" \
    --dataset "${IC_DS}:/ic" \
    --gpus 1 --shared-memory 200GiB --budget ai2/atec-climate \
    --allow-dirty --system-python --install "pip install --no-deps ." \
    -- python -I -m fme.coupled.inference "${SCRIPT_PATH}/pertic/${C}" 2>&1) || true
  echo "$out" | grep -qm1 "beaker.org/ex/" && echo "launched $JOB: $(echo "$out" | grep -om1 'https://beaker.org/ex/[A-Z0-9]*')" || echo "FAILED $JOB: $(echo "$out" | tail -3)"
done; done
