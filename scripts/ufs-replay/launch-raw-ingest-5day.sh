#!/bin/bash
# CPU Beaker job: 5-day coarsening (pipeline/raw_ingest_5day.py, no CM4 fields) of the per-year 6-hourly raw-ingest stores,
# mounted from their results datasets, into a NEW store in this job's results dataset. Touches no shared filesystem.
#   YEARS_FILE=<file with lines "YEAR RESULTS_DATASET"> ./launch-raw-ingest-5day.sh
set -euo pipefail
YEARS_FILE="${YEARS_FILE:?file with lines: YEAR RESULTS_DATASET}"
OUT_NAME="${OUT_NAME:-ufs-replay-ocean-1deg-19level-5day-1980-1993.zarr}"
MIN_RUNTIME="${MIN_RUNTIME:-3h}"
CLUSTERS="${CLUSTERS:-ai2/titan ai2/jupiter ai2/ceres}"
REPO_ROOT=$(git rev-parse --show-toplevel)
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SCRIPT_PATH=${SCRIPT_DIR#$REPO_ROOT/}
MOUNTS=$(while read -r Y R; do printf -- "--dataset %s:%s.zarr:/years/%s.zarr " "$R" "$Y" "$Y"; done < "$YEARS_FILE")
cd "$REPO_ROOT"
JOB="ufs-replay-raw-ingest-1deg-5day-1980-1993"
out=$(gantry run --name "$JOB" --task-name "$JOB" \
  --description "5-day coarsening of the 1980-1993 raw-ingest UFS 1deg 6-hourly stores, in phase with the 1994-2023 5-day store -> /results/${OUT_NAME}" \
  --workspace ai2/ace --priority high --min-runtime "$MIN_RUNTIME" \
  $(for X in $CLUSTERS; do printf -- "--cluster %s " "$X"; done) \
  $MOUNTS \
  --gpus 0 --cpus 16 --memory 200GiB --shared-memory 16GiB --budget ai2/atec-climate \
  --allow-dirty --python-manager conda --conda-file "${SCRIPT_PATH}/environment-raw-ingest.yaml" --install "echo no project install" \
  -- bash -c "set -e; cd ${SCRIPT_PATH}/pipeline; ls /years; python raw_ingest_5day.py /years /results/${OUT_NAME}" 2>&1) || true
echo "$out" | grep -qm1 "beaker.org/ex/" && echo "launched $JOB: $(echo "$out" | grep -om1 'https://beaker.org/ex/[A-Z0-9]*')" || { echo "FAILED $JOB: $(echo "$out" | tail -5)"; exit 1; }
