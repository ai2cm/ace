#!/bin/bash
# Dry runs before the first real launch: the committed configs, shortened with
# --override only. Job names end in -dry.
#
#   ./run-dry-run.sh stage1 [cm4|era5]       # masked-naive stage 1, both datasets by default:
#                                            # one epoch of 3,200 samples (400 iterations),
#                                            # validation and inline rollouts before and
#                                            # after it, EMA checkpoint saved at epoch 1
#   ./run-dry-run.sh finetune cm4 DATASET    # fine-tune from ema_ckpt_0001.tar of a stage-1
#                                            # dry-run result dataset (or era5): one epoch
#                                            # of 1,600 samples
#   ./run-dry-run.sh screen DATASET          # 700-step CM4 screen from ema_ckpt_0001.tar of
#                                            # the CM4 fine-tune dry-run result dataset
#   ./run-dry-run.sh resume RUN DATASET      # stage-1 resume of a finished 15-epoch run (e.g.
#                                            # cm4-masked-naive-ace2s-arch-rs1): epoch 16 of
#                                            # 3,200 samples in a new W&B run, not the original
#
# Throughput: steady-state s/iter in the training log (8 GPUs, batch 8, so
# samples/s/GPU = 1/(s/iter)); compare 3.5 (stage 1) and 2.73 (fine-tune) on H100.
# DRY_RUN=1 prints the gantry commands instead of submitting them.

set -e

SHORT_EPOCH=(max_epochs=1 ema_checkpoint_save_epochs.start=1 ema_checkpoint_save_epochs.step=1)
STAGE=${1:-}
shift || true
ARGS=("$@")
set --

case "$STAGE" in
  stage1)
    source "$(dirname "$0")/launch-common.sh"
    for dataset in ${ARGS[0]:-cm4 era5}; do
      run_training "$dataset-masked-naive-1-step-pretrain-daily.yaml" \
        "ace25-snow-$dataset-masked-naive-rs0-1-step-pretrain-dry" \
        seed=0 train_loader.sample_with_replacement=3200 "${SHORT_EPOCH[@]}"
    done
    ;;
  finetune)
    source "$(dirname "$0")/launch-common.sh"
    dataset="${ARGS[0]:?dataset cm4 or era5}"
    ckpt="${ARGS[1]:?stage-1 dry-run result dataset}"
    run_training "$dataset-masked-naive-multi-step-finetune-daily.yaml" \
      "ace25-snow-$dataset-masked-naive-rs0-ep1-ft0-finetune-dry" \
      --ckpt "$ckpt" --ckpt-file "$(ema_ckpt_file 1)" \
      seed=0 train_loader.sample_with_replacement=1600 "${SHORT_EPOCH[@]}"
    ;;
  screen)
    ckpt="${ARGS[0]:?fine-tune dry-run result dataset}"
    OVERRIDE="n_forward_steps=700"
    source "$(dirname "$0")/run-ace-evaluator.sh"
    run_evaluator cm4-masked-naive-rs0-ep1-ft0 "$ckpt" 1 screen 2h normal
    ;;
  resume)
    source "$(dirname "$0")/launch-common.sh"
    run="${ARGS[0]:?stage-1 run, e.g. cm4-masked-naive-ace2s-arch-rs1}"
    ckpt="${ARGS[1]:?its stage-1 result dataset}"
    run_training "${run%-rs*}-1-step-pretrain-daily-45ep-resume.yaml" \
      "ace25-snow-${run}-1-step-pretrain-to45-dry" --resume "$ckpt" \
      seed="${run##*-rs}" resume_results.resume_wandb=false train_loader.sample_with_replacement=3200 max_epochs=16
    ;;
  *)
    echo "usage: $0 stage1 [cm4|era5] | finetune cm4|era5 DATASET | screen DATASET | resume RUN DATASET" >&2
    exit 1
    ;;
esac
