#!/bin/bash
# Build the abrupt-4xCO2 ensemble ICs (piControl-0301-0306-0311_{ocean,atmosphere}_ic.nc,
# all 36 start times per file) with X6's 5-daily training-store masks, then
# optionally upload them to an empty GCS prefix without overwriting.
#
#   1. merge: create_coupled_ic.py with create-coupled-ic-cm4-abrupt4xCO2.yaml
#      -> OUTPUT_DIR/merged/ (= the 5556d72ba ICs)
#   2. mask:  -> OUTPUT_DIR/
#        v: IC variable; t: IC start time (36); c: cell, c in {1,...,180x360}
#        train(v): first X6 training store holding v (fme merge is first-wins)
#        train_nan(v,t,c) = isnan(train(v) at its time nearest t, cell c)
#        for v with train_nan somewhere:
#          ic'(v,t,c) = NaN if train_nan; FILL if not train_nan and isnan(ic); else ic
#        mask_<v>' = train mask_<v>
#      FILL = 0: training values at the filled cells are 0 (checked per t here).
#   3. upload (if GCS_PREFIX): refuse a non-empty prefix; gcloud --no-clobber.
#
# usage: make-coupled-ic-cm4-abrupt4xCO2.sh OUTPUT_DIR [GCS_PREFIX]
#   e.g. ... /tmp/ic gs://vcm-ml-intermediate/2026-12-05-cm4-abrupt-4xCO2-ensemble-1deg-coupled-ic-5dmask
# env: PYTHON (default python; the fme env with gcsfs),
#      BUILD_CONFIG (default: create-coupled-ic-cm4-abrupt4xCO2.yaml beside this script).
set -euo pipefail

output_dir=$(realpath -m "$1")
gcs_prefix=${2:-}
python=${PYTHON:-python}
config_dir=$(cd "$(dirname "$0")" && pwd)
repo_root=$(cd "$config_dir/../../../../.." && pwd)
build_config=${BUILD_CONFIG:-$config_dir/create-coupled-ic-cm4-abrupt4xCO2.yaml}

mkdir -p "$output_dir/merged"
work_dir=$(mktemp -d)
trap 'rm -rf "$work_dir"' EXIT

"$python" - "$build_config" "$work_dir/build.yaml" "$output_dir/merged" <<'EOF'
import sys, yaml
src, out, merged_dir = sys.argv[1:]
with open(src) as f:
    c = yaml.safe_load(f)
c["output_directory"] = merged_dir
with open(out, "w") as f:
    yaml.safe_dump(c, f)
EOF
prefix=$("$python" -c 'import sys, yaml; print(yaml.safe_load(open(sys.argv[1]))["output_prefix"])' "$build_config")
(cd "$repo_root/scripts/data_process" && "$python" create_coupled_ic.py --config "$work_dir/build.yaml")

"$python" - "$output_dir/merged" "$output_dir" "$prefix" <<'EOF'
import sys
import numpy as np
import xarray as xr

merged_dir, output_dir, prefix = sys.argv[1:]
FILL = 0.0
GS = "gs://vcm-ml-intermediate/"
TRAIN = {  # X6 train-config.yaml piControl merge order
    "ocean": ["2026-07-15-om4-picontrol-1deg-coupled-ocean.zarr",
              "2026-07-15-om4-picontrol-1deg-ocean-5daily.zarr"],
    "atmosphere": ["2026-07-15-om4-picontrol-1deg-coupled-atmosphere.zarr",
                   "2026-06-19-CM4-piControl-atmosphere-land-1deg-8layer-200yr.zarr"],
}

for component, stores in TRAIN.items():
    ic = xr.open_dataset(f"{merged_dir}/{prefix}_{component}_ic.nc")
    train = [xr.open_zarr(GS + s) for s in stores]
    out = ic.copy()
    for v in ic.data_vars:
        src = next((t for t in train if v in t.data_vars), None)
        if src is None:
            continue
        if v.startswith("mask_"):
            assert "time" not in src[v].dims and "time" not in ic[v].dims, v
            out[v] = ic[v].copy(data=src[v].values.astype(ic[v].dtype))
            print(f"{component}\t{v}\tmask cells changed {int((out[v].values != ic[v].values).sum())}")
            continue
        if "time" not in ic[v].dims or ic[v].dtype.kind != "f":
            continue
        t_train = src.indexes["time"].get_indexer(ic.indexes["time"], method="nearest")
        x_train = src[v].isel(time=t_train).values
        train_nan = np.isnan(x_train)
        if not train_nan.any():
            continue
        x = ic[v].values
        fill = ~train_nan & np.isnan(x)
        assert (x_train[fill] == FILL).all(), (component, v, np.unique(x_train[fill]))
        new = np.where(train_nan, np.nan, np.where(fill, FILL, x)).astype(x.dtype)
        out[v] = ic[v].copy(data=new)
        print(f"{component}\t{v}\tset NaN {int((train_nan & ~np.isnan(x)).sum())}\tfilled {int(fill.sum())}")
    path = f"{output_dir}/{prefix}_{component}_ic.nc"
    out.to_netcdf(path)
    print("wrote", path)
EOF

if [[ -n $gcs_prefix ]]; then
    if gcloud storage ls "${gcs_prefix%/}/" >/dev/null 2>&1; then
        echo "refusing upload: ${gcs_prefix%/}/ is not empty" >&2
        exit 1
    fi
    gcloud storage cp --no-clobber "$output_dir"/"$prefix"_{ocean,atmosphere}_ic.nc "${gcs_prefix%/}/"
fi
