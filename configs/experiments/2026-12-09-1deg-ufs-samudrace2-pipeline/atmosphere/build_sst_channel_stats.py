# ruff: noqa: E501
"""Add sea_surface_temperature (the held-SST channel of build_era5_sst_forcing.py) to the ERA5 statistics set.

Convention of the base set (Jeremy's 1990-2019 ERA5 statistics): mean and standard deviation over all cells and
times with every cell weighted equally (an area-weighted estimate gives 288.3 K for surface_temperature, the set has
279.1 K); the residual scale is the standard deviation of 6-hourly differences. Computed here from a random
sample of 6-hourly pairs in 1990-2019. `check` applies the same estimator to ERA5 surface_temperature, which must
reproduce the base set's numbers.

    python build_sst_channel_stats.py check
    python build_sst_channel_stats.py <held-SST store> <base stats dir> <out dir>
"""

import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import xarray as xr

ERA = "gs://vcm-ml-intermediate/2026-03-19-era5-1deg-8layer-1940-2025.zarr"
N = 3000


def estimate(ds, name, lat_name):
    t = pd.DatetimeIndex(ds.time.values)
    idx = np.where((t.year >= 1990) & (t.year <= 2019))[0][:-1]
    pick = np.sort(np.random.default_rng(0).choice(idx, N, replace=False))
    w = np.ones(
        (ds.sizes[lat_name], ds.sizes["longitude"])
    )  # the base set weights every cell equally
    w = w / w.sum()

    def one(i):
        a = ds[name].isel(time=slice(int(i), int(i) + 2)).values.astype("float64")
        d = a[1] - a[0]
        return (a[0] * w).sum(), (a[0] ** 2 * w).sum(), (d * w).sum(), (d**2 * w).sum()

    with ThreadPoolExecutor(32) as p:
        m1, m2, d1, d2 = np.mean(list(p.map(one, pick)), axis=0)
    return float(m1), float(np.sqrt(m2 - m1**2)), float(np.sqrt(d2 - d1**2))


if sys.argv[1] == "check":
    e = xr.open_zarr(ERA, chunks=None, storage_options={"token": "cloud"})
    print(
        "ERA5 surface_temperature mean, std, residual std:",
        [round(x, 4) for x in estimate(e, "surface_temperature", "latitude")],
    )
else:
    store, base, out = sys.argv[2 - 1 :]
    s = xr.open_zarr(store, chunks=None)
    mean, std, res = estimate(s, "bulk_sea_surface_temperature", "latitude")
    print(
        "bulk_sea_surface_temperature mean, std, residual std:",
        round(mean, 4),
        round(std, 4),
        round(res, 5),
    )
    for f, v in (
        ("centering", mean),
        ("scaling-full-field", std),
        ("scaling-residual", None),
    ):
        d = xr.open_dataset(f"{base}/{f}.nc").load()
        if v is None:
            # The channel is prescribed over open water and constant within a 5-day block, so its own
            # 6-hourly-difference scale (printed above) is tiny and would give this trivial output a loss weight
            # far above the real fields. It takes the skin temperature's residual scale instead.
            v = float(d["surface_temperature"])
            print("residual scale set to surface_temperature's:", v)
        d["bulk_sea_surface_temperature"] = xr.DataArray(
            np.asarray(v, dtype=d["surface_temperature"].dtype), attrs={"units": "K"}
        )
        d.attrs["history"] = (
            d.attrs.get("history", "")
            + " | sea_surface_temperature (ERA5 SST held over 5-day blocks, filled over land) added by build_sst_channel_stats.py"
        )
        d.to_netcdf(f"{out}/{f}.nc")
