#!/bin/bash
# Stage 2: multi-step fine-tuning from a stage-1 EMA epoch checkpoint.
#
#   ./run-ace-finetune.sh RUN STAGE1_DATASET [RUN STAGE1_DATASET ...]
#
# RUN is <arm>-rs<stage-1 seed>-ep<stage-1 epoch>-ft<fine-tune seed>, e.g.
# cm4-masked-naive-rs1-ep15-ft0 or era5-control-rs0-ep40-ft0. The epoch picks
# training_checkpoints/ema_ckpt_<epoch>.tar of the stage-1 result dataset, which is
# mounted at /weights/init_ckpt.tar; the fine-tune seed is passed as an override.
# Launch a seed's CM4 fine-tunes once its ema_ckpt_0015.tar exists. The datasets
# used for each launch are recorded in the README.

source "$(dirname "$0")/launch-common.sh"

if [[ $# -eq 0 || $(( $# % 2 )) -ne 0 ]]; then
  echo "usage: $0 RUN STAGE1_DATASET [RUN STAGE1_DATASET ...]" >&2; exit 1
fi

while [[ $# -gt 0 ]]; do
  run="$1"; ckpt="$2"; shift 2
  if [[ ! "$run" =~ ^(.+)-rs[0-9]+-ep([0-9]+)-ft([0-9]+)$ ]]; then
    echo "run $run is not <arm>-rs<seed>-ep<epoch>-ft<seed>" >&2; exit 1
  fi
  arm="${BASH_REMATCH[1]}"
  epoch="${BASH_REMATCH[2]}"
  ft_seed="${BASH_REMATCH[3]}"
  config="$arm-multi-step-finetune-daily.yaml"
  if [[ ! -f "$SCRIPT_PATH/$config" ]]; then
    echo "no fine-tuning config $config for run $run" >&2; exit 1
  fi
  run_training "$config" "ace25-snow-${run}-finetune" \
    --ckpt "$ckpt" --ckpt-file "$(ema_ckpt_file "$((10#$epoch))")" "seed=$ft_seed"
done
