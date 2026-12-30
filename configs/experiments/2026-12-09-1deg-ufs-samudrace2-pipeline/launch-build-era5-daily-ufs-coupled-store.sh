#!/bin/bash
# CPU Beaker job for build_era5_daily_ufs_coupled_store.py: daily ERA5 atmosphere stores relabelled to the daily UFS ocean stamps.
#   CHECKS_ONLY=1 ./launch-build-era5-daily-ufs-coupled-store.sh    # print the window / stress-sign / fraction checks, write nothing
#   ./launch-build-era5-daily-ufs-coupled-store.sh                  # checks, then write two NEW stores under /climate-default
set -euo pipefail
REPO_ROOT=$(git rev-parse --show-toplevel)
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SCRIPT_PATH=${SCRIPT_DIR#$REPO_ROOT/}
cd "$REPO_ROOT"
JOB=build-era5-1deg-daily-ufs-coupled-store${CHECKS_ONLY:+-checks}
out=$(gantry run --name "$JOB" --task-name "$JOB" \
  --description "daily 1deg ERA5 atmosphere store relabelled -6 h to the daily UFS ocean stamps, UFS-consistent fractions${CHECKS_ONLY:+ (checks only, nothing written)}" \
  --beaker-image "$(cat "$REPO_ROOT/latest_deps_only_image.txt")" \
  --workspace ai2/ace --priority urgent --min-runtime "${MIN_RUNTIME:-3h}" \
  --cluster ai2/phobos --gpus 0 --shared-memory 60GiB \
  --weka climate-default:/climate-default \
  --dataset "01M6SM21BWEG1DJ2XNM4WVARAJ:/era5frac/2026-11-05-era5-1deg-6h-ufs-coupled-fractions-1994-2023.zarr" \
  --budget ai2/atec-climate \
  --allow-dirty --system-python --install "pip install --no-deps . && pip install dask" \
  -- python "${SCRIPT_PATH}/build_era5_daily_ufs_coupled_store.py" /climate-default ${CHECKS_ONLY:+--checks-only} ${MAIN_ONLY:+--main-only} 2>&1) || true
echo "$out" | grep -qm1 "beaker.org/ex/" && echo "launched $JOB: $(echo "$out" | grep -om1 'https://beaker.org/ex/[A-Z0-9]*')" || { echo "FAILED $JOB: $(echo "$out" | tail -3)"; exit 1; }
