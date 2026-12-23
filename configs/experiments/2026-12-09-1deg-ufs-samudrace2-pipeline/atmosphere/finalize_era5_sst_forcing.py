# ruff: noqa: E501
"""Finish the store of build_era5_sst_forcing.py so it can be merged with the ERA5 store in either position.

- the held-SST channel is renamed bulk_sea_surface_temperature (the ERA5 store already holds a raw
sea_surface_temperature, and a merge takes the first source of a shared name)
- the ERA5 ak_*/bk_* scalars are copied in (a merged dataset takes its vertical coordinate from its first member)
- checks: time axis identical to the ERA5 store, no NaN, values at sampled times recomputed from ERA5

python finalize_era5_sst_forcing.py <store.zarr>
"""

import json
import os
import sys

import numpy as np
import pandas as pd
import xarray as xr
import zarr

ERA = "gs://vcm-ml-intermediate/2026-03-19-era5-1deg-8layer-1940-2025.zarr"
NEW = "bulk_sea_surface_temperature"
out = sys.argv[1]
e = xr.open_zarr(ERA, chunks=None, storage_options={"token": "cloud"})
if os.path.isdir(f"{out}/sea_surface_temperature"):
    os.rename(f"{out}/sea_surface_temperature", f"{out}/{NEW}")
g = zarr.open_group(out, mode="r+")
fill = float(g.attrs["fill_value_sea_surface_temperature"])
g.attrs["description"] = (
    "ERA5 bulk SST as the coupled model hands SST to the atmosphere, on the ERA5 1deg 6-hourly axis. "
    "sst_held = ERA5 sea_surface_temperature at the start of each 20-step (5-day) block, held over the block; blocks "
    "anchored at 1994-01-05T18. surface_temperature = ocean_fraction * sst_held + (1 - ocean_fraction) * ERA5 skin "
    "temperature where sst_held is finite, ERA5 skin temperature elsewhere. "
    f"{NEW} = sst_held where finite, {fill} K elsewhere (area-weighted mean of sst_held over a sample of "
    "training-year blocks). ak_*/bk_* copied from the ERA5 store. Built by build_era5_sst_forcing.py and "
    "finalize_era5_sst_forcing.py."
)
akbk = e[[v for v in e.data_vars if v.startswith(("ak_", "bk_"))]].load()
assert len(akbk.data_vars) == 18, list(akbk.data_vars)
for v in akbk.data_vars:
    if v not in g:
        a = (
            g.create_array(v, shape=(), dtype="float64", fill_value=None)
            if hasattr(g, "create_array")
            else g.create_dataset(v, shape=(), dtype="float64")
        )
        a[...] = float(akbk[v])
        a.attrs.update(
            {"_ARRAY_DIMENSIONS": []}
            | {
                k: (v2 if not isinstance(v2, np.generic) else v2.item())
                for k, v2 in akbk[v].attrs.items()
            }
        )
zarr.consolidate_metadata(out)

c = xr.open_zarr(out, chunks=None)
assert set(c.data_vars) == {"surface_temperature", NEW} | set(akbk.data_vars), sorted(
    c.data_vars
)
assert (
    np.array_equal(c.time.values, e.time.values)
    and np.allclose(c.latitude, e.latitude)
    and np.allclose(c.longitude, e.longitude)
)
for v in akbk.data_vars:
    assert float(c[v]) == float(akbk[v]), v
times = pd.DatetimeIndex(c.time.values)
i0 = int(np.where(times == pd.Timestamp("1994-01-05T18:00"))[0][0])
rng = np.random.default_rng(1)
worst = 0.0
for i in sorted(
    set(rng.choice(len(times), 60, replace=False))
    | {0, 1, i0 - 1, i0, i0 + 19, i0 + 20, len(times) - 1}
):
    b = i0 + ((i - i0) // 20) * 20
    b = max(b, 0)
    sst = e.sea_surface_temperature.isel(time=b).values
    skin = e.surface_temperature.isel(time=i).values
    of = e.ocean_fraction.isel(time=i).values
    ok = np.isfinite(sst)
    ts = np.where(ok, of * np.where(ok, sst, 0) + (1 - of) * skin, skin)
    held = np.where(ok, sst, fill)
    a = c.surface_temperature.isel(time=i).values
    h = c[NEW].isel(time=i).values
    assert np.isfinite(a).all() and np.isfinite(h).all()
    worst = max(worst, float(np.abs(a - ts).max()), float(np.abs(h - held).max()))
# every value of both fields finite and physical, read chunk by chunk
from concurrent.futures import ThreadPoolExecutor


def scan(k):
    lo = np.inf
    for v in ("surface_temperature", NEW):
        x = g[v][k : k + 20]
        if not np.isfinite(x).all():
            return -np.inf
        lo = min(lo, float(x.min()))
    return lo


with ThreadPoolExecutor(32) as pool:
    lows = np.array(list(pool.map(scan, range(0, len(times), 20))))
print("chunks scanned:", len(lows), "lowest value:", lows.min())
assert np.isfinite(lows).all() and lows.min() > 180
print("max abs difference from recomputation at sampled times:", worst)
assert worst < 1e-3
# every chunk file present: no NaN / zero blocks left unwritten
n = len(times)
for v in ("surface_temperature", NEW):
    k = len([f for f in os.listdir(f"{out}/{v}") if not f.startswith(".")])
    assert k == int(np.ceil(n / 20)), (v, k)
    m = np.array([float(c[v].isel(time=j).min()) for j in range(0, n, 997)])
    assert (m > 180).all(), (v, m.min())
print(
    json.dumps(
        {
            "variables": sorted(c.data_vars)[-3:],
            "times": [str(times[0]), str(times[-1])],
            "fill": fill,
        }
    )
)
print("FINALIZE_OK")
