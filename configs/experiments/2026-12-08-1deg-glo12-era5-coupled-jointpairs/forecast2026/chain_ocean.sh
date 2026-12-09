#!/bin/bash
# after the atmosphere ICs: Dataflow 2026 ocean states -> cm4vars store -> assemble ICs + configs
cd /home/troya/glo12-1deg/fc2026
echo "$(date -u +%T) atmosphere ICs: $(grep -c '^wrote' atmos/build.log)"
cd /home/troya/ace-glo12-levels/scripts/glorys/pipeline
conda run --no-capture-output -n glorys-ingest ./run-dataflow.sh DataflowRunner gs://vcm-ml-intermediate/2026-12-09-glo12-ocean-1deg-19level-5day-2026.zarr F90 2025-12-27 2026-12-06 --product glo12 --diagnostic_placeholders --no_forcing --regrid_weights gs://vcm-ml-intermediate/2026-09-17-GLORYS-trial-run/glorys-F90-weights.nc > /home/troya/glo12-1deg/dataflow_glo12_2026.log 2>&1
echo "$(date -u +%T) dataflow rc=$? $(grep -oE 'JOB_STATE_[A-Z]+' /home/troya/glo12-1deg/dataflow_glo12_2026.log | tail -1)"
cd /home/troya/glo12-1deg/fc2026
O=/home/troya/glo12-1deg/fc2026/glo12-2026-cm4vars.zarr; rm -rf $O
PYTHONPATH=/home/troya/ace-ufs-jointpairs /home/troya/miniconda3/envs/fme/bin/python -W ignore /home/troya/ace-ufs-jointpairs/configs/experiments/2026-12-08-1deg-glo12-era5-coupled-jointpairs/build_glo12_cm4vars_store.py gs://vcm-ml-intermediate/2026-12-09-glo12-ocean-1deg-19level-5day-2026.zarr $O /home/troya/glo12-1deg/ufs_stats none 2>&1 | tail -4 | cut -c1-300
/home/troya/miniconda3/envs/fme/bin/python -W ignore assemble_ics.py $O atmos bundle 2>&1 | tail -14 | cut -c1-300
ls bundle | wc -l; du -sh bundle
