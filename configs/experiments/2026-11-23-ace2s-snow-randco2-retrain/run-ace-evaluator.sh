#!/bin/bash
# Evaluation from best_inference_ckpt.tar of each stage-2 result dataset (mounted
# at /ckpt.tar; the fine-tune snapshots at the bottom mount their best_ckpt.tar),
# on 1 GPU per run:
#   1pctco2              the 1pctCO2 ramp from 0001-01-02 to 0130-11-13
#   picontrol            the 40-year tail 0311-0351, as in the 2026-09-29 round
#   randco2-<N>xco2      the held-out random-CO2 member ic_0003 at 1x, 2x and 4xCO2
# The six runs trained here get all five; the two pic-1pct fine-tunes of the
# 2026-10-06 round get the three random-CO2 members only, their ramp and
# piControl runs being reused. Configs are shared by the source sets and seeds of
# an arm (cm4-control-*, cm4-masked-naive-*). The 1pctco2 and picontrol runs write
# to $GCS_ROOT/<run>-<scenario>; the rest to the job's /results.
#
# Usage:
#   ./run-ace-evaluator.sh              # all runs listed at the bottom
#   ./run-ace-evaluator.sh randco2-4x   # optional substring filter on the job name
#
# Dry run (no config edit needed; the evaluator takes --override dotlists):
#   OVERRIDE="n_forward_steps=100 experiment_dir=/results" ./run-ace-evaluator.sh masked-naive-pic-1pct-randco2-rs0-1pctco2
# Job names then get a -dry suffix (set JOB_SUFFIX for another). DRY_RUN=1
# prints the gantry commands instead of submitting them.

set -e

SCRIPT_PATH=$(git rev-parse --show-prefix)  # relative to the root of the repository
WANDB_USERNAME=${WANDB_USERNAME:-bhenn1983}
REPO_ROOT=$(git rev-parse --show-toplevel)
JOB_GROUP="ace2s-snow-randco2-retrain"
CLUSTER="${CLUSTER:-ai2/jupiter}"
GCS_ROOT="gs://vcm-ml-intermediate/2026-11-23-ace2s-snow-randco2-retrain"
SELECT="${1:-}"

cd $REPO_ROOT  # so config path is valid no matter where we are running this script

run_evaluator() {
  local run="$1"
  local ckpt_dataset="$2"
  local scenario="$3"
  local min_runtime="$4"
  local priority="$5"
  local ckpt_file="${6:-training_checkpoints/best_inference_ckpt.tar}"
  local extra_override="${7:-}"
  local job_name="ace2s-snowfix-${run}-${scenario}-eval"
  local config_path="${SCRIPT_PATH}${run%-pic-1pct*}-${scenario}-evaluator.yaml"
  local experiment_dir="/results"
  case "$scenario" in
    1pctco2|picontrol) experiment_dir="$GCS_ROOT/${run}-${scenario}" ;;
  esac
  local override_args=(--override "experiment_dir=$experiment_dir" $extra_override)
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
    --description "ACE2S snow random-CO2 retrain evaluation: $run on $scenario"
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

evaluate_randco2_members() {
  local run="$1"
  local ckpt_dataset="$2"
  for level in 1x 2x 4x; do
    run_evaluator "$run" "$ckpt_dataset" "randco2-${level}co2" 8h normal
  done
}

evaluate_all_scenarios() {
  local run="$1"
  local ckpt_dataset="$2"
  # The ramp (~10 GPU-h plus writes) outlives the 8h min-runtime cap, so it runs
  # urgent to make preemption unlikely; the rest finish inside the cap.
  run_evaluator "$run" "$ckpt_dataset" 1pctco2 8h urgent
  run_evaluator "$run" "$ckpt_dataset" picontrol 8h normal
  evaluate_randco2_members "$run" "$ckpt_dataset"
}

evaluate_snapshot() {
  local run="$1"
  local ckpt_dataset="$2"
  # 1pctCO2 ramp only, without field writes (~3.5 GPU-h).
  run_evaluator "$run" "$ckpt_dataset" 1pctco2 8h normal training_checkpoints/best_ckpt.tar "data_writer.files=[]"
}

# Stage-2 result datasets (README); best_inference_ckpt.tar of each.
evaluate_randco2_members cm4-control-pic-1pct      01M4RE0QHT2DE8V0QRCEWM43VA
evaluate_randco2_members cm4-masked-naive-pic-1pct 01M4J32EDGBPFNG7W8PSANBFQN
# The runs trained here, added as their fine-tunes finish (launch each with its
# "<run>-" filter, so the lines above are not resubmitted).
evaluate_all_scenarios cm4-control-pic-1pct-rs1           01M8E6Z3Q75ZGA97ZX04EV2C37
evaluate_all_scenarios cm4-control-pic-1pct-randco2-rs0   01M8EY5JPAHSB3CNVWJ0W2806A
evaluate_all_scenarios cm4-control-pic-1pct-randco2-rs1   01M8GSZ0GTKERJ33SY8BCCT064
evaluate_all_scenarios cm4-masked-naive-pic-1pct-rs1      01M8H0YECPRZHBJDZ9JER630PX
evaluate_all_scenarios cm4-masked-naive-pic-1pct-randco2-rs0 01M8GT14RQ4E817675PJQ7FC3Z
evaluate_all_scenarios cm4-masked-naive-pic-1pct-randco2-rs1 01M8H0WKJRVNVQ98W50CTSKG7S
# Fine-tune snapshots (README), as <run>-ep<epoch>; launch with the "-ep" filter.
evaluate_snapshot cm4-control-pic-1pct-rs1-ep20               01M8BKAJS0DQP23NA2BBS99W60
evaluate_snapshot cm4-control-pic-1pct-rs1-ep34               01M8E3DQ02FC8S91CBMJYTPPS5
evaluate_snapshot cm4-control-pic-1pct-rs1-ep43               01M8F9KGMC9HH99N04TN9YYDBX
evaluate_snapshot cm4-masked-naive-pic-1pct-rs1-ep19          01M8CA8D08QPXF4D8VS2XCN1FY
evaluate_snapshot cm4-control-pic-1pct-randco2-rs0-ep20       01M8BTG58E7ZA7K6Z6TCP92RVX
evaluate_snapshot cm4-control-pic-1pct-randco2-rs0-ep30       01M8DZNSX7TQK6PX7AC8VT09N5
evaluate_snapshot cm4-control-pic-1pct-randco2-rs0-ep37       01M8F4R3KKKFD5NTPSZ790H4CB
evaluate_snapshot cm4-masked-naive-pic-1pct-randco2-rs0-ep20  01M8DP8J0D8VS4GR7DTAZ8X9HM
evaluate_snapshot cm4-masked-naive-pic-1pct-randco2-rs0-ep30  01M8F1P38QCM8XM08X0MSTTPPQ
evaluate_snapshot cm4-masked-naive-pic-1pct-randco2-rs0-ep36  01M8FW8H7NDCMRAAAVAVYN2VJV
evaluate_snapshot cm4-masked-naive-pic-1pct-randco2-rs1-ep18  01M8C80FEKST6R1GXTE23E39Z9
