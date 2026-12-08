# ruff: noqa
# mypy: ignore-errors
"""Corrector constant for GLO12 (same budget as ufs1980s/amip_constant/amip_constant.py):
constant = d<OHC*s>/dt (GLO12) - flux delivered - geothermal, over the GLO12 training period 2022-06..2024-12.
Flux delivered = atmosphere-only (AMIP, ERA5 SST/ice) run of ACE2.5-CM4-ERA5-6HR rebuilt flux where the GLO12 cell is fully
open ocean (land_fraction == 0, no ice), and in ice / coastal cells the UFS MOM6 hfds_total_area pentad climatology 2012-2021
(GLO12 has no hfds; the network's own hfds there was trained on MOM6's). Column heat content uses the store's own idepth/masks.
"""

import json
import sys

import numpy as np
import pandas as pd
import torch
import xarray as xr

from fme.core.constants import (
    DENSITY_OF_SEA_WATER_CM4,
    FREEZING_TEMPERATURE_KELVIN,
    LATENT_HEAT_OF_FREEZING,
    LATENT_HEAT_OF_VAPORIZATION,
    SPECIFIC_HEAT_OF_SEA_WATER_CM4,
)
from fme.core.coordinates import DepthCoordinate, LatLonCoordinates

GLO = (
    sys.argv[1]
    if len(sys.argv) > 1
    else "gs://vcm-ml-intermediate/2026-10-22-glo12-ocean-1deg-19level-5day-2022-2025.zarr"
)
UFS = "gs://vcm-ml-intermediate/ufs-replay-ocean-1deg-19level-5day/2026-11-29-ufs-replay-ocean-1deg-19level-1980-2023-cm4vars.zarr"
AMIP = "/home/troya/ufs1980s/amip_constant/actual/monthly_mean_predictions.nc"
RAD = ["DLWRFsfc", "DSWRFsfc", "ULWRFsfc", "USWRFsfc"]
OTH = ["LHTFLsfc", "SHTFLsfc", "PRATEsfc"]
NZ = 19
DT = 5 * 86400.0
g = xr.open_zarr(GLO, chunks=None).load()
print("GLO12 loaded", dict(g.sizes), flush=True)
u = xr.open_zarr(UFS, chunks=None)
am = xr.open_dataset(AMIP).isel(sample=0)
vt = pd.DatetimeIndex(am.valid_time.values)
mkey = {(t.year, t.month): k for k, t in enumerate(vt)}
A = {v: am[v].values for v in RAD + OTH}
# UFS MOM6 hfds pentad climatology 2012-2021
uh = u["hfds_total_area"].sel(time=slice("2012-01-01", "2021-12-31")).load()
ut = pd.DatetimeIndex(uh.time.values)
pent = np.minimum((ut.dayofyear - 1) // 5, 72)
hclim = np.stack([np.nanmean(uh.values[pent == k], 0) for k in range(73)])
print("UFS hfds clim ok", flush=True)
times = pd.DatetimeIndex(g.time.values)
area = LatLonCoordinates(
    lat=torch.as_tensor(g.lat.values), lon=torch.as_tensor(g.lon.values)
).area_weights.numpy()
mask = g.mask_2d.values == 1
w = np.where(mask, area, 0.0)
w = w / w.sum()
s = g.sea_surface_fraction.values
land = g.land_fraction.values
geo = float((np.nan_to_num(g.hfgeou.values) * s * w).sum())
depth = DepthCoordinate(
    idepth=torch.tensor([float(g[f"idepth_{k}"].values) for k in range(NZ + 1)]),
    mask=torch.as_tensor(
        np.stack([g[f"mask_{k}"].values for k in range(NZ)], -1), dtype=torch.float32
    ),
    deptho=torch.as_tensor(g.deptho.values, dtype=torch.float32),
)
rho_cp = SPECIFIC_HEAT_OF_SEA_WATER_CM4 * DENSITY_OF_SEA_WATER_CM4
mean = lambda x: float((np.nan_to_num(x) * w).sum())
ohc = np.array(
    [
        mean(
            rho_cp
            * depth.depth_integral(
                torch.as_tensor(
                    np.stack(
                        [g[f"thetao_{k}"].isel(time=i).values for k in range(NZ)], -1
                    )
                )
            ).numpy()
            * s
        )
        for i in range(len(times))
    ]
)


def net_flux(dlw, dsw, ulw, usw, lh, sh, pr, frozen, theta0):
    return (
        dsw
        - usw
        + dlw
        - ulw
        - lh
        - sh
        - frozen * LATENT_HEAT_OF_FREEZING
        + SPECIFIC_HEAT_OF_SEA_WATER_CM4
        * (pr - lh / LATENT_HEAT_OF_VAPORIZATION)
        * (theta0 + 273.15 - FREEZING_TEMPERATURE_KELVIN)
    )


rows = []
for i in range(len(times) - 1):
    th0 = g["thetao_0"].isel(time=i).values
    ice = g["ocean_sea_ice_fraction"].isel(time=i).values
    is_open = (land == 0) & (np.nan_to_num(ice, nan=1.0) == 0)
    mid = times[i] + pd.Timedelta(days=2.5)
    k = mkey[(mid.year, mid.month)]
    frozen = g["total_frozen_precipitation_rate"].isel(time=i + 1).values
    net = net_flux(*(A[v][k] for v in RAD), *(A[v][k] for v in OTH), frozen, th0)
    era = net_flux(
        *(g[v].isel(time=i + 1).values for v in RAD),
        *(g[v].isel(time=i + 1).values for v in OTH),
        frozen,
        th0,
    )
    hf = hclim[min((mid.dayofyear - 1) // 5, 72)]
    rows.append(
        {
            "dohc": (ohc[i + 1] - ohc[i]) / DT,
            "amip_open": mean(np.where(is_open, net * s, 0.0)),
            "era5_open": mean(np.where(is_open, era * s, 0.0)),
            "hfds_clim_notopen": mean(np.where(is_open, 0.0, hf)),
            "amip_everywhere": mean(net * s),
            "open_weight": float(w[is_open].sum()),
        }
    )
df = pd.DataFrame(rows, index=times[:-1])
df["flux_amip"] = df.amip_open + df.hfds_clim_notopen + geo
df["flux_era5"] = df.era5_open + df.hfds_clim_notopen + geo
res = {
    "store": GLO,
    "geothermal": geo,
    "ohc_GJ_m2": {str(t.date()): float(v / 1e9) for t, v in zip(times, ohc)},
    "periods": {},
}
for label, (a, b) in {
    "training 2022-06..2024-12": ("2022-06-01", "2024-12-31"),
    "2025 (held out)": ("2025-01-01", "2025-12-31"),
    "whole record": ("2022-06-01", "2025-12-31"),
    "two full years 2022-12..2024-12": ("2022-12-01", "2024-11-30"),
}.items():
    d = df[a:b]
    r = {c: float(d[c].mean()) for c in df.columns}
    r["constant_amip"] = r["dohc"] - r["flux_amip"]
    r["constant_era5flux"] = r["dohc"] - r["flux_era5"]
    r["n_steps"] = len(d)
    # dOHC/dt by linear fit as a cross-check on the endpoint difference
    tt = (d.index - d.index[0]).days.values * 86400.0
    oo = ohc[[times.get_loc(t) for t in d.index]]
    r["dohc_linfit"] = float(np.polyfit(tt, oo, 1)[0])
    res["periods"][label] = r
    print(label, json.dumps({k: round(v, 2) for k, v in r.items()}), flush=True)
json.dump(res, open("glo12_constant.json", "w"), indent=1)
ann = df.resample("QS").mean()[
    ["dohc", "flux_amip", "amip_open", "hfds_clim_notopen", "open_weight"]
]
print(ann.round(2).to_string())
