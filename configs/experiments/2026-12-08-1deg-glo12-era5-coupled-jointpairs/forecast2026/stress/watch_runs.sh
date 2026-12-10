#!/bin/bash
# ./watch_runs.sh <results dir> <scorer.py> <start>=<experiment id> ...   wait for jobs + committed results, fetch monthly files, score
export PATH=/home/troya/miniconda3/envs/fme/bin:$PATH
cd /home/troya/glo12-1deg/fc2026; R=$1; S=$2; shift 2
for i in $(seq 1 300); do
  left=0
  for kv in "$@"; do
    D=${kv%%=*}; E=${kv##*=}
    [ -f $R/$D/.complete ] && continue
    J=$(beaker experiment get $E --format json | jq -r '.[0].jobs[-1] | "\(.status.exitCode // "none") \(.result.beaker)"'); set -- $J "$@"; code=$1; ds=$2; shift 2
    if [ "$code" = none ]; then left=$((left+1)); continue; fi
    if [ "$code" != 0 ]; then echo "$D FAILED exit $code ($E)"; exit 1; fi
    C=$(beaker dataset get $ds --format json | jq -r '.[0].committed // ""')
    case "$C" in ""|0001*) left=$((left+1)); continue;; esac
    rm -rf $R/$D; mkdir -p $R/$D
    beaker dataset fetch $ds --prefix ocean/monthly_mean_predictions.nc -o $R/$D > /dev/null 2>&1
    beaker dataset fetch $ds --prefix atmosphere/monthly_mean_predictions.nc -o $R/$D > /dev/null 2>&1
    if [ -f $R/$D/atmosphere/monthly_mean_predictions.nc ] && [ -f $R/$D/ocean/monthly_mean_predictions.nc ]; then touch $R/$D/.complete; echo "$(date -u +%T) $D fetched (committed $C)"; else left=$((left+1)); fi
  done
  [ $left = 0 ] && break
  sleep 120
done
[ $left = 0 ] || { echo "timed out with $left unfinished"; exit 1; }
python $S 2>&1 | grep -v -i "warn\|upgrade"
