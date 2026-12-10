#!/bin/bash
# Stage 1: 1-step pre-training. CM4 arms on pic-1pct-randco2 (15 epochs; each
# masked-naive arm's seed-0 run is its 45-epoch length check), ERA5 arms (40 epochs).
# One config per arm; the seed is passed as an override.
#
#   ./run-ace-train.sh                       # all runs
#   ./run-ace-train.sh era5-masked-naive-rs0 # a subset
#
# The configs run validation and the inline rollouts before the first iteration,
# so a data problem fails a job in its first hour. DRY_RUN=1 prints the gantry
# commands instead of submitting them.

source "$(dirname "$0")/launch-common.sh"

ALL_RUNS=(cm4-masked-naive-rs0 cm4-masked-naive-rs1 cm4-masked-naive-rs2 cm4-masked-naive-rs3
          cm4-control-rs0 cm4-control-rs1
          era5-masked-naive-rs0 era5-masked-naive-rs1 era5-control-rs0
          cm4-masked-naive-ace2s-arch-rs0 cm4-masked-naive-ace2s-arch-rs1 cm4-masked-naive-ace2s-arch-rs2)

RUNS=("$@")
if [[ ${#RUNS[@]} -eq 0 ]]; then
  RUNS=("${ALL_RUNS[@]}")
fi
for run in "${RUNS[@]}"; do
  if [[ ! " ${ALL_RUNS[*]} " =~ " $run " ]]; then
    echo "unknown run $run; choose from ${ALL_RUNS[*]}" >&2
    exit 1
  fi
done

for run in "${RUNS[@]}"; do
  arm="${run%-rs*}"
  seed="${run##*-rs}"
  config="$arm-1-step-pretrain-daily.yaml"
  if [[ "$run" == cm4-masked-naive-rs0 || "$run" == cm4-masked-naive-ace2s-arch-rs0 ]]; then
    config="$arm-1-step-pretrain-daily-45ep.yaml"
  fi
  run_training "$config" "ace25-snow-${run}-1-step-pretrain" "seed=$seed"
done
