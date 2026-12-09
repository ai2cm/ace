# ruff: noqa
# mypy: ignore-errors
"""ERA5/ERA5T -> 1deg 8-layer ACE2.5 atmosphere initial condition at one 6-hourly instant.

Reuses scripts/operational_ic (ERA5T spectral transform, ARCO readers) and scripts/era5's
_process_model_level_data with output grid F90, the grid of the 2026-03-19 ERA5 1deg 8-layer store.
    python atmos_ic_1deg.py <out dir> <YYYY-MM-DDTHH> [...]      (env samudrace-oper)
"""

import sys

import numpy as np  # noqa: F401  (before torch in this env)
import pandas as pd
import xarray as xr

OPER = "/home/troya/ace-glo12-levels/scripts/operational_ic"
sys.path.insert(0, OPER)
import logging  # noqa: E402

import atmos_ic  # noqa: E402
import era5t_transform  # noqa: E402
from common import era5_pipeline  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
GRID = "F90"
PROG = ["PRESsfc", "surface_temperature"] + [
    f"{v}_{k}"
    for v in (
        "air_temperature",
        "specific_total_water",
        "eastward_wind",
        "northward_wind",
    )
    for k in range(8)
]


def build(t: pd.Timestamp, source: str = "auto") -> xr.Dataset:
    ep = era5_pipeline()
    if source == "auto":
        ar = atmos_ic._store_stops(atmos_ic.ARCO_MODEL_LEVEL)
        source = "final" if atmos_ic._covers(ar["final"], t) else "era5t"
    if source == "era5t" and not era5t_transform.is_populated(t):
        raise RuntimeError(f"ERA5T not populated at {t}")
    ds_model = atmos_ic.model_level(t, source)
    ds_sfc = atmos_ic.surface_fields(t)
    ak, bk = ep._get_ak_bk(ds_model)
    ml = ep._process_model_level_data(
        ds_model, ds_sfc, ak, bk, GRID, ep.DEFAULT_OUTPUT_LAYER_INDICES
    )
    out = xr.Dataset({v: ml[v] for v in ml.data_vars})
    if "time" not in out.dims:
        out = out.expand_dims(time=[t.to_datetime64()])
    out = out.assign_coords(time=[t.to_datetime64()])
    for v in out.data_vars:
        if out[v].dtype == np.float64:
            out[v] = out[v].astype(np.float32)
    out.attrs = {
        "source": f"ERA5 ({source}) instant {t} via scripts/era5 _process_model_level_data on {GRID}"
    }
    missing = [v for v in PROG if v not in out]
    assert not missing, missing
    return out


if __name__ == "__main__":
    outdir = sys.argv[1]
    for s in sys.argv[2:]:
        t = pd.Timestamp(s)
        ds = build(t)
        path = f"{outdir}/atmos_prog_{t:%Y-%m-%dT%H}.nc"
        ds.to_netcdf(path)
        print(
            "wrote",
            path,
            dict(ds.sizes),
            len(ds.data_vars),
            ds.attrs["source"],
            flush=True,
        )
