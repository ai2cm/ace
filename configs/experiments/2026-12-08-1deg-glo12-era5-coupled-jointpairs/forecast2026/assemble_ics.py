# ruff: noqa
# mypy: ignore-errors
"""Assemble per-start IC files + inference configs for the 2026 1deg GLO12 forecasts into the bundle directory.

    python assemble_ics.py <glo12 2026 cm4vars zarr> <atmos prog dir> <bundle dir>      (env fme)
ocean_ic_<D>.nc  : the cm4vars state stamped D 18Z (GLO12 daily mean of day D) + statics.
atmos_ic_<D>.nc  : ERA5 instant D 18Z (34 prognostic fields) + forcing at D 18Z + the GLO12 fractions, as the coupled
                   fractions store defines them (sea_ice_fraction = concentration x sea_surface_fraction, NaN where no ocean).
config_<D>.yaml  : fme.coupled.inference config (paths under /ic, results in /results).
"""

import glob
import sys

import numpy as np
import pandas as pd
import xarray as xr
import yaml

ocean_store, atmos_dir, bundle = sys.argv[1:4]
o = xr.open_zarr(ocean_store, chunks=None)
af = xr.open_zarr(f"{bundle}/atmos_forcing.zarr", chunks=None)
ssf = o.sea_surface_fraction.values
lf = o.land_fraction.values
MEMBERS = {"2026-08-31": 16, "2026-09-30": 16, "2026-10-30": 16, "2026-11-29": 16}
O_NAMES = [
    "sst",
    "thetao_0",
    "thetao_5",
    "thetao_10",
    "so_0",
    "ocean_sea_ice_fraction",
    "sea_ice_volume",
    "zos",
]
A_NAMES = [
    "TMP2m",
    "PRATEsfc",
    "total_frozen_precipitation_rate",
    "PRMSL",
    "h500",
    "TMP850",
    "UGRD10m",
    "VGRD10m",
    "surface_temperature",
    "PRESsfc",
]
for f in sorted(glob.glob(f"{atmos_dir}/atmos_prog_*.nc")):
    t = pd.Timestamp(f.split("atmos_prog_")[1][:13])
    tag = f"{t:%Y-%m-%d}"
    oc = o.sel(time=[t]).load()
    assert np.isfinite(oc.thetao_0.values).sum() > 40000, tag
    for v in oc.data_vars:
        oc[v].encoding = {}
    oc.to_netcdf(f"{bundle}/ocean_ic_{tag}.nc")
    a = (
        xr.open_dataset(f)
        .load()
        .rename({"latitude": "lat", "longitude": "lon"})
        .assign_coords(lat=o.lat.values, lon=o.lon.values)
    )
    assert pd.Timestamp(a.time.values[0]) == t
    ice = np.nan_to_num(oc.ocean_sea_ice_fraction.values[0])
    sif = np.where(ssf > 0, ice * ssf, np.nan).astype("float32")
    a["sea_ice_fraction"] = (("time", "lat", "lon"), sif[None])
    a["ocean_fraction"] = (
        ("time", "lat", "lon"),
        np.clip(1 - lf - np.nan_to_num(sif), 0, 1).astype("float32")[None],
    )
    a["land_fraction"] = (("lat", "lon"), lf.astype("float32"))
    a["sea_surface_fraction"] = (("lat", "lon"), ssf.astype("float32"))
    fa = af.sel(time=[t]).load()
    for v in ("DSWRFtoa", "carbon_dioxide", "HGTsfc", "lake_fraction"):
        a[v] = fa[v]
    a.to_netcdf(f"{bundle}/atmos_ic_{tag}.nc")
    n = MEMBERS.get(tag, 8)
    cfg = {
        "experiment_dir": "/results",
        "n_coupled_steps": 72,
        "coupled_steps_in_memory": 4,
        "n_ensemble_per_ic": n,
        "checkpoint_path": "/ckpt.tar",
        "logging": {
            "log_to_screen": True,
            "log_to_wandb": True,
            "log_to_file": True,
            "project": "ace-samudra-coupled-cm4",
            "entity": "ai2cm",
        },
        "initial_condition": {
            "ocean": {"path": f"/ic/ocean_ic_{tag}.nc", "engine": "netcdf4"},
            "atmosphere": {"path": f"/ic/atmos_ic_{tag}.nc", "engine": "netcdf4"},
        },
        "forcing_loader": {
            "num_data_workers": 1,
            "atmosphere": {
                "dataset": {
                    "data_path": "/ic",
                    "file_pattern": "atmos_forcing.zarr",
                    "engine": "zarr",
                }
            },
            "ocean": {
                "dataset": {
                    "data_path": "/ic",
                    "file_pattern": "ocean_forcing.zarr",
                    "engine": "zarr",
                }
            },
        },
        "data_writer": {
            "atmosphere": {
                "names": A_NAMES,
                "save_prediction_files": False,
                "save_monthly_files": True,
            },
            "ocean": {
                "names": O_NAMES,
                "save_prediction_files": False,
                "save_monthly_files": True,
            },
        },
        "aggregator": {"log_global_mean_time_series": True},
    }
    open(f"{bundle}/config_{tag}.yaml", "w").write(yaml.safe_dump(cfg, sort_keys=False))
    nino = float(oc.sst.sel(lat=slice(-5, 5), lon=slice(190, 240)).mean()) - 273.15
    print(
        tag,
        "members",
        n,
        "| Nino3.4 SST %.2f C | T2m-layer7 mean %.1f K | ice cells %d"
        % (nino, float(a.air_temperature_7.mean()), int((ice > 0.15).sum())),
        flush=True,
    )
