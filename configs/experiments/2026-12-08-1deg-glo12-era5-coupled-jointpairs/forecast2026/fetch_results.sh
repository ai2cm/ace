#!/bin/bash
# fetch monthly outputs of every finished forecast job (latest launch per start wins)
export PATH=/home/troya/miniconda3/envs/fme/bin:$PATH
cd /home/troya/glo12-1deg/fc2026
grep -oE "forecast-2026-[0-9-]+: https://beaker.org/ex/[A-Z0-9]+" launch.log | sed -E 's/forecast-(2026-[0-9-]+): .*ex\//\1 /' | awk '{a[$1]=$2} END{for(k in a) print k,a[k]}' | sort | while read D E; do
  [ -f results/$D/ocean/monthly_mean_predictions.nc ] && [ -f results/$D/atmosphere/monthly_mean_predictions.nc ] && { echo "$D have"; continue; }
  J=$(beaker experiment get $E --format json | jq -r '.[0].jobs[-1] | "\(.status.exitCode // "none") \(.result.beaker)"'); set -- $J
  [ "$1" = 0 ] || { echo "$D not done ($1)"; continue; }
  mkdir -p results/$D
  beaker dataset fetch $2 --prefix ocean/monthly_mean_predictions.nc -o results/$D > /dev/null 2>&1
  beaker dataset fetch $2 --prefix atmosphere/monthly_mean_predictions.nc -o results/$D > /dev/null 2>&1
  [ -f results/$D/atmosphere/monthly_mean_predictions.nc ] && echo "$D fetched" || echo "$D fetch incomplete (results not committed yet?)"
done
