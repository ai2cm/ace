#!/bin/bash
# Build the extended 5-day UFS replay ocean record and its coupled surface-fraction store
# from the per-year 6-hourly stores of launch-raw-ingest.sh. Runs on local disk
# (about 350 GB while the yearly stores are present; ran on a 29 GB machine).
#
#   WORK=/path/with/space ./build-extended-record.sh
#
# Steps (each leaves a marker in $WORK and is skipped when rerun):
#   1. fetch   the yearly stores listed in $YEARS_FILE (lines "YEAR BEAKER_DATASET")
#   2. 5day    coarsen them to 5-day steps in phase with the 1994-2023 store
#   3. join    append the 1994-2023 store, add the CM4 placeholder fields
#   4. frac    surface fractions on the ERA5 6-hourly axis
# Then copy the two stores to GCS and weka:
#   gsutil -m rsync -r $WORK/out/$OCEAN_NAME $GCS_OCEAN_DIR/$OCEAN_NAME
#   gsutil -m rsync -r $WORK/out/$FRAC_NAME  $GCS_FRAC_DIR/$FRAC_NAME
#   ../data_process/gcs_to_weka.sh $GCS_OCEAN_DIR/$OCEAN_NAME /climate-default/$OCEAN_NAME \
#                                  $GCS_FRAC_DIR/$FRAC_NAME  /climate-default/$FRAC_NAME
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
WORK="${WORK:?directory for the yearly stores and outputs}"
YEARS_FILE="${YEARS_FILE:-$HERE/datasets/raw-ingest-1deg-1980-1993.txt}"
LATER_STORE="${LATER_STORE:-gs://vcm-ml-intermediate/ufs-replay-ocean-1deg-19level-5day/2026-10-06-ufs-replay-ocean-1deg-19level-1994-2023.zarr}"
DATE="${DATE:-$(date +%Y-%m-%d)}"
OCEAN_NAME="${OCEAN_NAME:-$DATE-ufs-replay-ocean-1deg-19level-1980-2023-cm4vars.zarr}"
FRAC_NAME="${FRAC_NAME:-$DATE-era5-1deg-6h-ufs-coupled-fractions-1980-2025.zarr}"
GCS_OCEAN_DIR="${GCS_OCEAN_DIR:-gs://vcm-ml-intermediate/ufs-replay-ocean-1deg-19level-5day}"
GCS_FRAC_DIR="${GCS_FRAC_DIR:-gs://vcm-ml-intermediate}"
PYTHON="${PYTHON:-python}"   # the environment of environment-raw-ingest.yaml
mkdir -p "$WORK/years" "$WORK/out"
log() { echo "$(date -u +%FT%T) $*"; }

while read -r YEAR DATASET; do
  [ -f "$WORK/years/$YEAR.fetched" ] && continue
  rm -rf "$WORK/years/$YEAR.zarr"
  beaker dataset fetch "$DATASET" --prefix "$YEAR.zarr" --concurrency 256 -o "$WORK/years" --quiet
  # every timestep of the year must be marked done and none failed
  expected=$(( ( $(date -ud "$((YEAR + 1))-01-01" +%s) - $(date -ud "$YEAR-01-01" +%s) ) / 21600 ))
  done_steps=$(ls "$WORK/years/$YEAR.zarr/.done" | wc -l)
  [ "$done_steps" = "$expected" ] || { echo "$YEAR: $done_steps of $expected timesteps"; exit 1; }
  [ "$(cat "$WORK/years/$YEAR.zarr/.failed.json")" = "[]" ] || { echo "$YEAR has failed timesteps"; exit 1; }
  touch "$WORK/years/$YEAR.fetched"
  log "fetched $YEAR ($(ls "$WORK/years/$YEAR.zarr/.fallback" 2>/dev/null | wc -l) atmosphere files from a fallback copy)"
done < "$YEARS_FILE"

cd "$HERE/pipeline"
if [ ! -f "$WORK/5day.ok" ]; then
  rm -rf "$WORK/5day.zarr"
  $PYTHON raw_ingest_5day.py "$WORK/years" "$WORK/5day.zarr"
  touch "$WORK/5day.ok"; log "5-day store written"
fi
if [ ! -f "$WORK/join.ok" ]; then
  rm -rf "$WORK/out/$OCEAN_NAME"
  $PYTHON join_segments.py "$WORK/5day.zarr" "$LATER_STORE" "$WORK/out/$OCEAN_NAME" --cm4vars
  touch "$WORK/join.ok"; log "joined store written"
fi
if [ ! -f "$WORK/frac.ok" ]; then
  rm -rf "$WORK/out/$FRAC_NAME"
  $PYTHON build_coupled_fractions.py "$WORK/out/$OCEAN_NAME" "$WORK/out/$FRAC_NAME"
  touch "$WORK/frac.ok"; log "fraction store written"
fi
log "done: $WORK/out/$OCEAN_NAME and $WORK/out/$FRAC_NAME"
