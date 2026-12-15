#!/bin/bash
# Multi-GPU evaluator benchmark (see README). Runs the 2026-12-03-ace25-snow-retrain
# checkpoint cm4-masked-naive-rs1-ep15-ft0 epoch 5 with torchrun on N GPUs:
#   zarr-<N>gpu    1pctco2-zarr-evaluator.yaml, N = 1, 2, 4; writes to $GCS_ROOT/zarr-<N>gpu
#   netcdf-<N>gpu  1pctco2-netcdf-evaluator.yaml, N = 1, 4; writes to the job's /results
#
# Usage:
#   ./run.sh               # all five runs
#   ./run.sh zarr-4gpu     # optional substring filter on the job name
#
# Dry run: OVERRIDE="n_forward_steps=100" ./run.sh <filter> (job names get a -dry suffix,
# set JOB_SUFFIX for another). DRY_RUN=1 prints the gantry commands instead of submitting.

set -e

SCRIPT_PATH=$(git rev-parse --show-prefix)  # relative to the root of the repository
WANDB_USERNAME=${WANDB_USERNAME:-bhenn1983}
REPO_ROOT=$(git rev-parse --show-toplevel)
JOB_GROUP="multi-gpu-evaluator-benchmark"
CLUSTER="${CLUSTER:-ai2/jupiter}"
GCS_ROOT="gs://vcm-ml-intermediate/2026-12-14-multi-gpu-evaluator-benchmark"
CKPT_DATASET="01M91RKCW1ENJ24RJYS504X8HD"  # cm4-masked-naive-rs1-ep15-ft0 fine-tune result
CKPT_FILE="training_checkpoints/ema_ckpt_0005.tar"
SELECT="${1:-}"

cd "$REPO_ROOT"  # so config path is valid no matter where we are running this script

run_benchmark() {
  local writer="$1"
  local n_gpus="$2"
  local arm="${writer}-${n_gpus}gpu"
  local job_name="multi-gpu-evaluator-benchmark-${arm}"
  local config_path="${SCRIPT_PATH}1pctco2-${writer}-evaluator.yaml"
  local suffix="${JOB_SUFFIX:-}"
  if [ -n "${OVERRIDE:-}" ]; then
    suffix="${JOB_SUFFIX--dry}"
  fi
  local experiment_dir="/results"
  if [ "$writer" == zarr ]; then
    experiment_dir="$GCS_ROOT/${arm}${suffix}"
  fi
  local override_args=(--override "experiment_dir=$experiment_dir")
  if [ -n "${OVERRIDE:-}" ]; then
    override_args+=($OVERRIDE)
  fi
  job_name="${job_name}${suffix}"

  if [ -n "$SELECT" ] && [[ "$job_name" != *"$SELECT"* ]]; then
    return 0
  fi

  python -m fme.ace.validate_config --config_type evaluator "$config_path"

  local cmd=(gantry run
    --name "$job_name"
    --task-name "$job_name"
    --description "Multi-GPU evaluator benchmark: $arm"
    --beaker-image "$(cat "$REPO_ROOT/latest_deps_only_image.txt")"
    --workspace ai2/ace
    --priority normal
    --min-runtime 8h
    --cluster "$CLUSTER"
    --weka climate-default:/climate-default
    --env WANDB_USERNAME="$WANDB_USERNAME"
    --env WANDB_NAME="$job_name"
    --env WANDB_JOB_TYPE=inference
    --env WANDB_RUN_GROUP="$JOB_GROUP"
    --env GOOGLE_APPLICATION_CREDENTIALS=/tmp/google_application_credentials.json
    --env-secret WANDB_API_KEY=wandb-api-key-ai2cm-sa
    --dataset-secret google-credentials:/tmp/google_application_credentials.json
    --dataset "$CKPT_DATASET:$CKPT_FILE:/ckpt.tar"
    --gpus "$n_gpus"
    --shared-memory 50GiB
    --budget ai2/atec-climate
    --system-python
    --install "pip install --no-deps ."
    -- torchrun --nproc_per_node "$n_gpus" -m fme.ace.evaluator "$config_path" "${override_args[@]}")

  if [[ -n "${DRY_RUN:-}" ]]; then
    printf '%q ' "${cmd[@]}"; echo
  else
    "${cmd[@]}"
  fi
}

for n_gpus in 1 2 4; do
  run_benchmark zarr "$n_gpus"
done
for n_gpus in 1 4; do
  run_benchmark netcdf "$n_gpus"
done
