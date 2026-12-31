#!/bin/bash
# 1deg UFS + ERA5 joint-pairs coupled fine-tune, SamudrACE2 recipe (config from make_joint_config.py). 8 GPUs.
#   OCEAN_DS=<UFS ocean fine-tune results> ./launch-joint.sh
#   EXISTING_RESULTS_DS=<results dataset> OCEAN_DS=... ./launch-joint.sh   # continue a previous submission
set -euo pipefail
ATMOS_DS="${ATMOS_DS:-01M7RB15DWN6N4GMFN37363CBQ}"                 # ERA5 fine-tune (10 epochs) of the CM4 atmosphere ace2p5_ft_multistep-rs2 (01M776VD0FMXFD6MYN8BVDTM4R)
ATMOS_CKPT="${ATMOS_CKPT:-training_checkpoints/best_inference_ckpt.tar}"
OCEAN_DS="${OCEAN_DS:?results dataset of the UFS ocean fine-tune (launch-ocean-ft.sh)}"
OCEAN_CKPT="${OCEAN_CKPT:-training_checkpoints/best_inference_ckpt.tar}"
OCEAN_STATS_DS="${OCEAN_STATS_DS:-01M6F9VRGMY0NYX19R37PRTW92}"     # 1deg UFS 2026-10-06 stats
ATMOS_STATS_DS="${ATMOS_STATS_DS:-01KXNT0RA6VX2YTZ8WJ936Q5RS:coupled_atmosphere}"   # CM4 stats: this atmosphere's own normalization
FRAC_DS="${FRAC_DS:-01M6SM21BWEG1DJ2XNM4WVARAJ}"                   # era5-1deg-6h-ufs-coupled-fractions-1994-2023
FRAC_ZARR=2026-11-05-era5-1deg-6h-ufs-coupled-fractions-1994-2023.zarr
N_GPUS="${N_GPUS:-8}"
PRIORITY="${PRIORITY:-high}"
MIN_RUNTIME="${MIN_RUNTIME:-6h}"
CLUSTERS="${CLUSTERS:-ai2/titan ai2/jupiter ai2/ceres}"
REPO_ROOT=$(git rev-parse --show-toplevel)
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SCRIPT_PATH=${SCRIPT_DIR#$REPO_ROOT/}
BEAKER_USERNAME=$(beaker account whoami --format=json | jq -r '.[0].name')
cd "$REPO_ROOT"
OTAG="${OTAG:-samudrace2-o2a2}"
VARIANT="${VARIANT:-}"   # ftjoint-ufssst: make_ftjoint_config.py; ufssst: uncoupled atmosphere batches over the replay SST (make_joint_config.py <constant> ufssst)
JOB="samudra-ufs1deg-era5-${OTAG}-jointpairs-helical${VARIANT:+-$VARIANT}${TAG:+-$TAG}"
case "$VARIANT" in ftjoint*) JOB=${JOB/-helical/} ;; esac   # ftjoint-ufssst: the two-stage recipe's joint stage (make_ftjoint_config.py), not the helical schedules
CFG="${SCRIPT_PATH}/ufs1deg-era5-samudrace2-jointpairs${VARIANT:+-$VARIANT}${EXISTING_RESULTS_DS:+-resume}.yaml"
DESC="SamudrACE2 joint-pairs recipe with helical schedules (ocean / joint pairs / uncoupled atmosphere${VARIANT:+ over replay SST})"
case "$VARIANT" in alt|alt-*|fta-*)   # alternating stage 2 (make_alt_config.py [seed], make_alt_twins.py): OTAG=samudrace2-o2a2-fto-then VARIANT=alt | alt-seed1 | alt-ncs4 ...
  JOB="samudra-ufs1deg-era5-${OTAG}-${VARIANT}${TAG:+-$TAG}"
  CFG="${SCRIPT_PATH}/ufs1deg-era5-samudrace2-fto-then-${VARIANT}${EXISTING_RESULTS_DS:+-resume}.yaml"
  DESC="SamudrACE2 weights, ALTERNATING stage 2"
  case "$VARIANT" in fta-*) DESC="SamudrACE2 weights, FTA stage 2 (ocean frozen)" ;; esac ;;
esac
RUN=(torchrun --nproc_per_node="${N_GPUS}" -m fme.coupled.train "${CFG}")
# SNAPSHOTS=1: keep a copy of every latest checkpoint (run_with_snapshots.sh; set checkpoint_every_n_batches in the config)
[ -n "${SNAPSHOTS:-}" ] && RUN=(bash "${SCRIPT_PATH}/run_with_snapshots.sh" "${N_GPUS}" "${CFG}")
out=$(gantry run --name "$JOB" --task-name "$JOB" \
  --description "1deg UFS + ERA5 coupled FT, ${DESC}, atmosphere ${ATMOS_DS}:${ATMOS_CKPT}, ocean ${OCEAN_DS}:${OCEAN_CKPT}" \
  --beaker-image "$(cat "$REPO_ROOT/latest_deps_only_image.txt")" \
  --workspace ai2/ace --priority "$PRIORITY" --min-runtime "$MIN_RUNTIME" \
  $(for C in $CLUSTERS; do printf -- "--cluster %s " "$C"; done) \
  --weka climate-default:/climate-default \
  --env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  --env FME_COLLECTIVE_TIMEOUT_MINUTES=120 \
  --env WANDB_USERNAME="$BEAKER_USERNAME" --env WANDB_NAME="$JOB" \
  --env WANDB_JOB_TYPE=training --env WANDB_RUN_GROUP=samudra-ufs1deg-era5-coupled-ft \
  --env-secret WANDB_API_KEY=wandb-api-key-ai2cm-sa \
  --dataset "${OCEAN_STATS_DS}:/ocean_stats" \
  --dataset "${ATMOS_STATS_DS}:/atmos_stats" \
  --dataset "${OCEAN_DS}:${OCEAN_CKPT}:/ocean_ckpt.tar" \
  --dataset "${ATMOS_DS}:${ATMOS_CKPT}:/atmos_ckpt.tar" \
  --dataset "${FRAC_DS}:/era5frac/${FRAC_ZARR}" \
  ${EXISTING_RESULTS_DS:+--dataset "${EXISTING_RESULTS_DS}:/existing-results"} \
  --gpus "$N_GPUS" --shared-memory 840GiB --budget ai2/atec-climate \
  --allow-dirty --system-python --install "pip install --no-deps ." \
  -- "${RUN[@]}" 2>&1) || true
echo "$out" | grep -qm1 "beaker.org/ex/" && echo "launched $JOB: $(echo "$out" | grep -om1 'https://beaker.org/ex/[A-Z0-9]*')" || { echo "FAILED $JOB: $(echo "$out" | tail -3)"; exit 1; }
