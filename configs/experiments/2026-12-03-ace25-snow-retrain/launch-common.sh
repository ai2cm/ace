#!/bin/bash
# Shared launcher for the stage scripts in this directory. Source it, then call
#   run_training CONFIG_FILENAME JOB_NAME [--ckpt BEAKER_DATASET --ckpt-file PATH]
#                [--resume BEAKER_DATASET] [--wandb-name NAME] [OVERRIDE ...]
# --ckpt mounts PATH (e.g. training_checkpoints/ema_ckpt_0015.tar) of the given
# Beaker dataset at /weights/init_ckpt.tar, where the fine-tuning configs read it
# (the file alone, not the whole result dataset). --resume mounts a finished training
# run's training_checkpoints/ckpt.tar and wandb_run_id under /stage1, where the resume
# configs' resume_results reads them. --wandb-name sets the W&B run name (default
# JOB_NAME); a resumed run keeps its original name. Set DRY_RUN=1 to print the gantry
# command instead of submitting it.

set -e

SCRIPT_PATH=$(git rev-parse --show-prefix)  # relative to the root of the repository
SCRIPT_PATH="${SCRIPT_PATH%/}"
WANDB_USERNAME=${WANDB_USERNAME:-bhenn1983}
REPO_ROOT=$(git rev-parse --show-toplevel)
JOB_GROUP="ace25-snow-retrain"
CLUSTER="${CLUSTER:-ai2/jupiter}"

# train_loader.batch_size is a global batch split across ranks, so more ranks means
# less activation memory per GPU for the same math. 4 ranks fits titan's 180 GiB
# B200s; jupiter's 80 GiB H100s need 8.
case "$CLUSTER" in
  ai2/titan) N_GPUS=4 ;;
  ai2/jupiter) N_GPUS=8 ;;
  *) echo "no GPU-memory profile for cluster $CLUSTER" >&2; exit 1 ;;
esac

cd $REPO_ROOT  # so config path is valid no matter where we are running this script

run_training() {
  local config_filename="$1"
  local job_name="$2"
  local CONFIG_PATH="$SCRIPT_PATH/$config_filename"
  shift 2

  local ckpt_dataset=""
  local ckpt_file=""
  local resume_dataset=""
  local wandb_name="$job_name"
  local override_args=()
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --ckpt) ckpt_dataset="$2"; shift 2 ;;
      --ckpt-file) ckpt_file="$2"; shift 2 ;;
      --resume) resume_dataset="$2"; shift 2 ;;
      --wandb-name) wandb_name="$2"; shift 2 ;;
      *) override_args+=("$1"); shift ;;
    esac
  done

  local ckpt_arg=()
  if [[ -n "$ckpt_dataset" ]]; then
    if [[ -z "$ckpt_file" ]]; then
      echo "--ckpt needs --ckpt-file" >&2; exit 1
    fi
    ckpt_arg=(--dataset "$ckpt_dataset:$ckpt_file:/weights/init_ckpt.tar")
  fi
  if [[ -n "$resume_dataset" ]]; then
    ckpt_arg+=(--dataset "$resume_dataset:training_checkpoints/ckpt.tar:/stage1/training_checkpoints/ckpt.tar"
               --dataset "$resume_dataset:wandb_run_id:/stage1/wandb_run_id")
  fi

  python -m fme.ace.validate_config --config_type train "$CONFIG_PATH"

  # Extract additional args from config header
  local extra_args=()
  while IFS= read -r line; do
    [[ "$line" =~ ^#\ arg:\ (.*) ]] && extra_args+=(${BASH_REMATCH[1]})
  done < "$CONFIG_PATH"

  local cmd=(gantry run
    --name "$job_name"
    --task-name "$job_name"
    --description "ACE2.5 snow retrain: $job_name"
    --beaker-image "$(cat $REPO_ROOT/latest_deps_only_image.txt)"
    --workspace ai2/ace
    --priority high
    --min-runtime 8h
    --cluster "$CLUSTER"
    --weka climate-default:/climate-default
    "${extra_args[@]}"
    "${ckpt_arg[@]}"
    --env WANDB_USERNAME="$WANDB_USERNAME"
    --env WANDB_NAME="$wandb_name"
    --env WANDB_JOB_TYPE=training
    --env WANDB_RUN_GROUP="$JOB_GROUP"
    --env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    --env GOOGLE_APPLICATION_CREDENTIALS=/tmp/google_application_credentials.json
    --env-secret WANDB_API_KEY=wandb-api-key-ai2cm-sa
    --dataset-secret google-credentials:/tmp/google_application_credentials.json
    --gpus $N_GPUS
    --shared-memory 400GiB
    --budget ai2/atec-climate
    --system-python
    --install "pip install --no-deps ."
    -- torchrun --nproc_per_node $N_GPUS -m fme.ace.train $CONFIG_PATH)
  if [[ ${#override_args[@]} -gt 0 ]]; then
    cmd+=(--override "${override_args[@]}")
  fi

  if [[ -n "${DRY_RUN:-}" ]]; then
    printf '%q ' "${cmd[@]}"; echo
  else
    "${cmd[@]}"
  fi
}

# Fine-tune run names are <arm>-rs<stage-1 seed>-ep<stage-1 epoch>-ft<fine-tune seed>,
# e.g. cm4-masked-naive-rs0-ep15-ft1; stage-1 run names are <arm>-rs<seed>.
ema_ckpt_file() {
  printf 'training_checkpoints/ema_ckpt_%04d.tar' "$1"
}
