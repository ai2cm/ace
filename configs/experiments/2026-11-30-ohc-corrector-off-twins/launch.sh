#!/bin/bash
# Twins of the CM4 1deg piControl evals with the ocean heat content correction removed (all other ocean
# corrections kept), 20 years from 0151-01-06. Usage, from inside the repo:
#   KIND=coupled|ocean CORR=on|off [RUN=piC-onestep] NAME=<label> CKPT_DS=<beaker dataset> CKPT_FILE=<path in it> ./launch.sh
set -e
KIND="${KIND:?coupled or ocean}"; CORR="${CORR:?on or off}"; NAME="${NAME:?}"; CKPT_DS="${CKPT_DS:?}"; CKPT_FILE="${CKPT_FILE:?}"
PRIORITY="${PRIORITY:-high}"; MIN_RUNTIME="${MIN_RUNTIME:-1h}"; CLUSTERS="${CLUSTERS:-ai2/titan ai2/jupiter ai2/ceres}"
REPO_ROOT=$(git rev-parse --show-toplevel); SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); SCRIPT_PATH=${SCRIPT_DIR#$REPO_ROOT/}
[ "$KIND" = coupled ] && MODULE=fme.coupled.evaluator || MODULE=fme.ace.evaluator
RUN="${RUN:-piC-ic0151-20yr}"  # or piC-onestep: one step from many control dates, temperature fields saved
JOB="${NAME}-${RUN}-ohc-corrector-${CORR}"
cd "$REPO_ROOT"
gantry run --name "$JOB" --task-name "$JOB" \
  --description "piControl 20-yr eval of ${CKPT_DS}:${CKPT_FILE}, ocean heat content correction ${CORR}" \
  --beaker-image "$(cat "$REPO_ROOT/latest_deps_only_image.txt")" \
  --workspace ai2/ace --priority "$PRIORITY" --min-runtime "$MIN_RUNTIME" \
  $(for X in $CLUSTERS; do printf -- "--cluster %s " "$X"; done) \
  --weka climate-default:/climate-default \
  --env WANDB_USERNAME="$(beaker account whoami --format=json | jq -r '.[0].name')" --env WANDB_NAME="$JOB" \
  --env WANDB_JOB_TYPE=inference --env WANDB_RUN_GROUP=ohc-corrector-off-twins \
  --env-secret WANDB_API_KEY=wandb-api-key-ai2cm-sa \
  --dataset "${CKPT_DS}:${CKPT_FILE}:/ckpt.tar" \
  --gpus 1 --shared-memory 100GiB --budget ai2/atec-climate \
  --system-python --install "pip install --no-deps ." \
  -- python -I -m $MODULE "${SCRIPT_PATH}/${KIND}-${RUN}-ohc-corrector-${CORR}.yaml"
