#!/bin/bash
# Evaluation of fine-tune EMA epoch checkpoints (training_checkpoints/ema_ckpt_<E>.tar
# of each stage-2 result dataset, mounted at /ckpt.tar), on 1 GPU per run.
#
# CM4 scenarios (configs cm4-<arm>-<scenario>-evaluator.yaml; the masked-naive-ace2s-arch
# runs use the masked-naive ones, since the architecture comes from the checkpoint):
#   screen           the trained ramp 0001-01-02 to 0090-11-13, no field writes;
#                    fine-tune epochs 5, 10, 15 and 20 of every run; picks each
#                    run's checkpoint
#   1pctco2          the ramp 0001-01-02 to 0130-11-13 (test period 0091-0130)
#   test-restart     the test period from CM4's 0091-01-01 state to 0130-11-12
#   picontrol        the 40-year tail 0311-0351
#   randco2-<N>xco2  the held-out random-CO2 member ic_0003 at 1x, 2x and 4xCO2
# The last five run for each fine-tune's selected checkpoint only.
# ERA5 scenarios: holdout (8 x 5-year members) from fine-tune epoch 10, and
# holdout-gain-cap for the masked-naive runs.
#
# The 1pctco2, test-restart, picontrol and holdout runs write to
# $GCS_ROOT/<run>-e<epoch>-<scenario>; the rest to the job's /results.
#
# Usage:
#   ./run-ace-evaluator.sh             # all runs listed at the bottom
#   ./run-ace-evaluator.sh -e15-screen # optional substring filter on the job name
#
# Dry run (no config edit needed; the evaluator takes --override dotlists):
#   OVERRIDE="n_forward_steps=700" ./run-ace-evaluator.sh <filter>
# Job names then get a -dry suffix (set JOB_SUFFIX for another). DRY_RUN=1 prints
# the gantry commands instead of submitting them.

set -e

SCRIPT_PATH=$(git rev-parse --show-prefix)  # relative to the root of the repository
WANDB_USERNAME=${WANDB_USERNAME:-bhenn1983}
REPO_ROOT=$(git rev-parse --show-toplevel)
JOB_GROUP="ace25-snow-retrain"
CLUSTER="${CLUSTER:-ai2/jupiter}"
GCS_ROOT="gs://vcm-ml-intermediate/2026-12-03-ace25-snow-retrain"
SELECT="${1:-}"

cd $REPO_ROOT  # so config path is valid no matter where we are running this script

run_evaluator() {
  local run="$1"
  local ckpt_dataset="$2"
  local epoch="$3"
  local scenario="$4"
  local min_runtime="$5"
  local priority="$6"
  local label="${run}-e${epoch}"
  local job_name="ace25-snow-${label}-${scenario}-eval"
  local arm="${run%-rs*}"
  local config_path="${SCRIPT_PATH}${arm%-ace2s-arch}-${scenario}-evaluator.yaml"
  local ckpt_file
  ckpt_file=$(printf 'training_checkpoints/ema_ckpt_%04d.tar' "$epoch")
  local experiment_dir="/results"
  case "$scenario" in
    1pctco2|test-restart|picontrol|holdout|holdout-gain-cap)
      experiment_dir="$GCS_ROOT/${label}-${scenario}" ;;
  esac
  local override_args=(--override "experiment_dir=$experiment_dir")
  local suffix="${JOB_SUFFIX:-}"
  if [ -n "${OVERRIDE:-}" ]; then
    suffix="${JOB_SUFFIX--dry}"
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
    --description "ACE2.5 snow retrain evaluation: $label on $scenario"
    --beaker-image "$(cat $REPO_ROOT/latest_deps_only_image.txt)"
    --workspace ai2/ace
    --priority "$priority"
    --min-runtime "$min_runtime"
    --cluster "$CLUSTER"
    --weka climate-default:/climate-default
    --env WANDB_USERNAME="$WANDB_USERNAME"
    --env WANDB_NAME="$job_name"
    --env WANDB_JOB_TYPE=inference
    --env WANDB_RUN_GROUP="$JOB_GROUP"
    --env GOOGLE_APPLICATION_CREDENTIALS=/tmp/google_application_credentials.json
    --env-secret WANDB_API_KEY=wandb-api-key-ai2cm-sa
    --dataset-secret google-credentials:/tmp/google_application_credentials.json
    --dataset "$ckpt_dataset:$ckpt_file:/ckpt.tar"
    --gpus 1
    --shared-memory 50GiB
    --budget ai2/atec-climate
    --system-python
    --install "pip install --no-deps ."
    -- python -I -m fme.ace.evaluator "$config_path" "${override_args[@]}")

  if [[ -n "${DRY_RUN:-}" ]]; then
    printf '%q ' "${cmd[@]}"; echo
  else
    "${cmd[@]}"
  fi
}

screen_checkpoints() {
  local run="$1"
  local ckpt_dataset="$2"
  shift 2
  for epoch in "$@"; do
    run_evaluator "$run" "$ckpt_dataset" "$epoch" screen 8h normal
  done
}

evaluate_selected() {
  local run="$1"
  local ckpt_dataset="$2"
  local epoch="$3"
  run_evaluator "$run" "$ckpt_dataset" "$epoch" 1pctco2 8h high
  run_evaluator "$run" "$ckpt_dataset" "$epoch" test-restart 8h normal
  run_evaluator "$run" "$ckpt_dataset" "$epoch" picontrol 8h normal
  for level in 1x 2x 4x; do
    run_evaluator "$run" "$ckpt_dataset" "$epoch" "randco2-${level}co2" 8h normal
  done
}

evaluate_era5() {
  local run="$1"
  local ckpt_dataset="$2"
  run_evaluator "$run" "$ckpt_dataset" 10 holdout 8h normal
  if [[ "$run" == era5-masked-naive-* ]]; then
    run_evaluator "$run" "$ckpt_dataset" 10 holdout-gain-cap 8h normal
  fi
}

# Stage-2 result datasets (README), added as the fine-tunes finish; launch each
# with a filter so earlier lines are not resubmitted.
#   screen_checkpoints <run> <dataset> 5 10 15 20
#   evaluate_selected <run> <dataset> <selected epoch>
#   evaluate_era5 <run> <dataset>
