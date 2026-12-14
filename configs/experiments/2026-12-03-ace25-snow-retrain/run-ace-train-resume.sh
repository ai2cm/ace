#!/bin/bash
# Stage 1 continued: a finished 15-epoch stage-1 run trained on to epoch 45.
#
#   ./run-ace-train-resume.sh RUN STAGE1_DATASET [RUN STAGE1_DATASET ...]
#
# RUN is <arm>-rs<seed>, e.g. cm4-masked-naive-ace2s-arch-rs1, and STAGE1_DATASET its
# result dataset. The run's training_checkpoints/ckpt.tar and wandb_run_id are mounted
# under /stage1, and <arm>-1-step-pretrain-daily-45ep-resume.yaml resumes from them at
# epoch 16 in the same W&B run (same name); the Beaker job is named
# ace25-snow-<run>-1-step-pretrain-to45. Its result dataset holds the EMA checkpoints
# from epoch 20 on; the earlier ones stay in STAGE1_DATASET.

source "$(dirname "$0")/launch-common.sh"

if [[ $# -eq 0 || $(( $# % 2 )) -ne 0 ]]; then
  echo "usage: $0 RUN STAGE1_DATASET [RUN STAGE1_DATASET ...]" >&2; exit 1
fi

while [[ $# -gt 0 ]]; do
  run="$1"; dataset="$2"; shift 2
  if [[ ! "$run" =~ ^(.+)-rs([0-9]+)$ ]]; then
    echo "run $run is not <arm>-rs<seed>" >&2; exit 1
  fi
  arm="${BASH_REMATCH[1]}"
  seed="${BASH_REMATCH[2]}"
  config="$arm-1-step-pretrain-daily-45ep-resume.yaml"
  if [[ ! -f "$SCRIPT_PATH/$config" ]]; then
    echo "no resume config $config for run $run" >&2; exit 1
  fi
  run_training "$config" "ace25-snow-${run}-1-step-pretrain-to45" \
    --resume "$dataset" --wandb-name "ace25-snow-${run}-1-step-pretrain" "seed=$seed"
done
