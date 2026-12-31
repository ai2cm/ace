#!/bin/bash
# Build the perturbed ocean initial conditions (pertic/make_perturbed_ocean_ic.py): CPU job with weka; results = ic_p1..6.nc
#   PERT_DS=<dataset with perturbations.nc> ./launch-pertic-build.sh
set -euo pipefail
PERT_DS="${PERT_DS:?dataset holding perturbations.nc}"
MIN_RUNTIME="${MIN_RUNTIME:-1h}"; PRIORITY="${PRIORITY:-high}"; CLUSTERS="${CLUSTERS:-ai2/titan ai2/jupiter ai2/ceres}"
REPO_ROOT=$(git rev-parse --show-toplevel); SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); SCRIPT_PATH=${SCRIPT_DIR#$REPO_ROOT/}
cd "$REPO_ROOT"; JOB=samudra-ufs1deg-pertic-build
out=$(gantry run --name "$JOB" --task-name "$JOB" \
  --description "Perturbed ocean initial conditions for the 2002-2011 hindcasts of the 24-hour model (reanalysis-ensemble perturbations ${PERT_DS})" \
  --beaker-image "$(cat "$REPO_ROOT/latest_deps_only_image.txt")" \
  --workspace ai2/ace --priority "$PRIORITY" --min-runtime "$MIN_RUNTIME" \
  $(for X in $CLUSTERS; do printf -- "--cluster %s " "$X"; done) \
  --weka climate-default:/climate-default \
  --dataset "${PERT_DS}:/pert" \
  --gpus 0 --cpus 8 --memory 96GiB --budget ai2/atec-climate \
  --allow-dirty --system-python --install "pip install --no-deps ." \
  -- python "${SCRIPT_PATH}/pertic/make_perturbed_ocean_ic.py" 2>&1) || true
echo "$out" | grep -qm1 "beaker.org/ex/" && echo "launched $JOB: $(echo "$out" | grep -om1 'https://beaker.org/ex/[A-Z0-9]*')" || { echo "FAILED $JOB: $(echo "$out" | tail -3)"; exit 1; }
