"""Derive the ocean heat content corrector's constant from the training data alone.

The corrector (fme.core.corrector.ocean, method scaled_temperature) sets the
global heat content after each 5-day step to

    <OHC_in * s> + (<F> + constant_unaccounted_heating) * dt

with <.> the area mean over the ocean mask, s the sea surface fraction and F the
net heat flux per total cell area: the surface flux rebuilt from the forcing
fields where the cell is fully open ocean (land_fraction == 0 and no sea ice;
surface_energy_flux_correction prescribed_open_ocean), hfds_total_area
elsewhere, plus the geothermal flux. This evaluates that budget on the target
data, with the target hfds_total_area standing in for the generated one, and
returns the constant that closes it on average over the training years:

    constant = mean over training steps of ( d<OHC * s>/dt - <F> )

No model output enters. The rebuilt flux is computed for two forcing families:
the UFS store's own fields (FV3) and the ERA5 5-day means written by
build_era5_ocean_forcing_store.py.

    python derive_unaccounted_heating.py <era5 forcing zarr> <out.json>
"""

import json
import sys
from concurrent.futures import ThreadPoolExecutor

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

UFS = (
    "gs://vcm-ml-intermediate/ufs-replay-ocean-1deg-19level-5day/"
    "2026-11-29-ufs-replay-ocean-1deg-19level-1980-2023-cm4vars.zarr"
)
NZ = 19
DT = 5 * 86400.0
RAD = ["DLWRFsfc", "DSWRFsfc", "ULWRFsfc", "USWRFsfc"]
OTH = ["LHTFLsfc", "SHTFLsfc", "PRATEsfc", "total_frozen_precipitation_rate"]
TRAIN = {
    "1994 record (1994-2001 + 2012-2021)": [(1994, 2001), (2012, 2021)],
    "1980 record (1980-2001 + 2012-2021)": [(1980, 2001), (2012, 2021)],
    "1994-2022, all years": [(1994, 2022)],
}


def rebuilt_flux(rad_next, oth_now, theta0):
    """fme.core.corrector.ocean._compute_ocean_net_surface_energy_flux."""
    dlw, dsw, ulw, usw = rad_next
    lh, sh, pr, frozen = oth_now
    base = dsw - usw + dlw - ulw - lh - sh - frozen * LATENT_HEAT_OF_FREEZING
    mass = (
        SPECIFIC_HEAT_OF_SEA_WATER_CM4
        * (pr - lh / LATENT_HEAT_OF_VAPORIZATION)
        * (theta0 + 273.15 - FREEZING_TEMPERATURE_KELVIN)
    )
    return base + mass


def main(era5_forcing: str, out: str):
    ufs = xr.open_zarr(UFS, chunks=None)
    era = xr.open_zarr(era5_forcing, chunks=None)
    assert np.array_equal(ufs.time.values, era.time.values)
    times = pd.DatetimeIndex(ufs.time.values)
    n = len(times)
    area = LatLonCoordinates(
        lat=torch.as_tensor(ufs.lat.values), lon=torch.as_tensor(ufs.lon.values)
    ).area_weights.numpy()
    mask = ufs.mask_2d.values == 1
    w = np.where(mask, area, 0.0)
    w = w / w.sum()
    s = ufs.sea_surface_fraction.values
    land = ufs.land_fraction.values
    geo = float((np.nan_to_num(ufs.hfgeou.values) * s * w).sum())
    # the corrector's own depth integral (level masks, partial bottom cells)
    depth = DepthCoordinate(
        idepth=torch.tensor([float(ufs[f"idepth_{k}"].values) for k in range(NZ + 1)]),
        mask=torch.as_tensor(
            np.stack([ufs[f"mask_{k}"].values for k in range(NZ)], -1),
            dtype=torch.float32,
        ),
        deptho=torch.as_tensor(ufs.deptho.values, dtype=torch.float32),
    )
    rho_cp = SPECIFIC_HEAT_OF_SEA_WATER_CM4 * DENSITY_OF_SEA_WATER_CM4

    def heat_content(theta):
        return rho_cp * depth.depth_integral(torch.as_tensor(theta)).numpy()

    def mean(x):
        return float((np.nan_to_num(x) * w).sum())

    def load(ds, names, i):
        return [ds[v].isel(time=i).values for v in names]

    def one(i):
        """Step from time i to i + 1."""
        th_in = np.stack(load(ufs, [f"thetao_{k}" for k in range(NZ)], i), -1)
        th_out = np.stack(load(ufs, [f"thetao_{k}" for k in range(NZ)], i + 1), -1)
        ohc_in = heat_content(th_in)
        ohc_out = heat_content(th_out)
        ice = ufs["ocean_sea_ice_fraction"].isel(time=i).values
        is_open = (land == 0) & (np.nan_to_num(ice, nan=1.0) == 0)
        hfds = ufs["hfds_total_area"].isel(time=i + 1).values
        row = {
            "dohc": (mean(ohc_out * s) - mean(ohc_in * s)) / DT,
            "hfds_all": mean(hfds),
            "open_weight": float(w[is_open].sum()),
        }
        for fam, ds in (("fv3", ufs), ("era5", era)):
            net = rebuilt_flux(load(ds, RAD, i + 1), load(ds, OTH, i), th_in[..., 0])
            row[fam] = mean(np.where(is_open, net * s, hfds)) + geo
            row[fam + "_rebuilt_everywhere"] = mean(net * s) + geo
        return row

    with ThreadPoolExecutor(64) as pool:
        rows = []
        for k, r in enumerate(pool.map(one, range(n - 1))):
            rows.append(r)
            if k % 200 == 0:
                print("step", k, "of", n - 1, flush=True)
    df = pd.DataFrame(rows, index=times[:-1])
    # the 1993/94 join between the two replay segments is not a physical step
    df = df[~((df.index >= "1993-12-16") & (df.index < "1994-01-05"))]
    res: dict = {"geothermal": geo, "annual": {}, "constants": {}}
    for y, g in df.groupby(df.index.year):
        res["annual"][int(y)] = {c: float(g[c].mean()) for c in df.columns}
    for label, spans in TRAIN.items():
        sel = np.zeros(len(df), bool)
        for a, b in spans:
            sel |= (df.index.year >= a) & (df.index.year <= b)
        g = df[sel]
        res["constants"][label] = {
            c: float((g["dohc"] - g[c]).mean())
            for c in (
                "fv3",
                "era5",
                "fv3_rebuilt_everywhere",
                "era5_rebuilt_everywhere",
            )
        } | {
            "hfds_everywhere": float((g["dohc"] - g["hfds_all"]).mean() - geo),
            "open_weight": float(g["open_weight"].mean()),
            "n_steps": int(sel.sum()),
        }
        print(label, json.dumps(res["constants"][label], indent=1), flush=True)
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
