# ruff: noqa: E501
"""ERA5 bulk SST the way the coupled model hands SST to the atmosphere, on the ERA5 1deg 6-hourly axis 1940-2025.

In coupled stepping the atmosphere's surface_temperature over open water is the ocean's sst (bulk, top layer) of the
5-day ocean stamp, held for the 20 atmosphere steps that follow. The ERA5 fine-tune instead sees ERA5's 6-hourly skin
temperature there. This store gives the ERA5 fine-tune the coupled view (Troy 2026-12-23), from ERA5's own
sea_surface_temperature (bulk, NaN over land and in about 20% of the partly-land cells):

  sst_held                 sea_surface_temperature at the start of each 5-day block, held over the block. Blocks are
                           20 steps, anchored so that 1994-01-05T18 (the first UFS replay ocean stamp) starts a block.
  surface_temperature      open_fraction * sst_held + (1 - open_fraction) * ERA5 skin temperature where sst_held is
                           finite, ERA5 skin temperature elsewhere; open_fraction = ERA5 ocean_fraction (1 - land -
                           sea ice) of that 6-hourly step.                         ["train ACE as it is coupled"]
  bulk_sea_surface_temperature  sst_held where finite, FILL elsewhere; FILL = area-weighted mean of sst_held over its finite
                           cells in a sample of training-year blocks. Named apart from the raw
                           sea_surface_temperature of the ERA5 store.
                                                                                  ["SST as its own input channel"]

Same grid, dimension names and time encoding as the ERA5 store, so it can go first in a merge with it.

    python build_era5_sst_forcing.py <out.zarr>
"""

import sys
from concurrent.futures import ThreadPoolExecutor

import dask.array as da
import numpy as np
import pandas as pd
import xarray as xr
import zarr

ERA = "gs://vcm-ml-intermediate/2026-03-19-era5-1deg-8layer-1940-2025.zarr"
ANCHOR = pd.Timestamp("1994-01-05T18:00")
BLOCK = 20
out = sys.argv[1]
e = xr.open_zarr(ERA, chunks=None, storage_options={"token": "cloud"})
times = pd.DatetimeIndex(e.time.values)
nt = len(times)
assert (np.diff(times.values) == np.timedelta64(6, "h")).all()
i0 = int(np.where(times == ANCHOR)[0][0])
first = i0 % BLOCK  # index of the first full block start
starts = [0] + list(range(first, nt, BLOCK)) if first else list(range(0, nt, BLOCK))
bounds = list(zip(starts, starts[1:] + [nt]))
assert i0 in starts and all(0 < b - a <= BLOCK for a, b in bounds)
lat = e.latitude.values
w = np.cos(np.deg2rad(lat))[:, None] * np.ones((1, len(e.longitude)))

# FILL from a sample of training-year blocks (1940-1979, 1994-2001, 2012-2021)
train = [
    k
    for k, (a, _) in enumerate(bounds)
    if times[a].year <= 1979
    or 1994 <= times[a].year <= 2001
    or 2012 <= times[a].year <= 2021
]
sample = train[:: max(1, len(train) // 400)]


def block_mean(k):
    s = e["sea_surface_temperature"].isel(time=bounds[k][0]).values
    ok = np.isfinite(s)
    return float((s[ok] * w[ok]).sum() / w[ok].sum())


with ThreadPoolExecutor(32) as p:
    FILL = round(float(np.mean(list(p.map(block_mean, sample)))), 2)
print("FILL", FILL, "from", len(sample), "blocks", flush=True)

NEW = "bulk_sea_surface_temperature"
names = ["surface_temperature", NEW]
attrs = {
    "surface_temperature": dict(e.surface_temperature.attrs)
    | {"note": "open-water part = ERA5 sea_surface_temperature held over 5-day blocks"},
    NEW: dict(e.sea_surface_temperature.attrs)
    | {"note": f"held over 5-day blocks; {FILL} K where ERA5 has no SST"},
}
full = xr.Dataset(
    {
        n: (
            ("time", "latitude", "longitude"),
            da.zeros((nt, 180, 360), chunks=(BLOCK, 180, 360), dtype="float32"),
            attrs[n],
        )
        for n in names
    },
    coords={
        "time": np.asarray(times),
        "latitude": lat,
        "longitude": e.longitude.values,
    },
    attrs={
        "description": __doc__,
        "fill_value_sea_surface_temperature": FILL,
        "block_anchor": str(ANCHOR),
        "source": ERA,
    },
)
full.to_zarr(
    out,
    mode="w",
    compute=False,
    zarr_format=2,
    encoding={
        "time": {
            "units": e.time.encoding["units"],
            "calendar": e.time.encoding["calendar"],
            "dtype": "float64",
        }
    }
    | {n: {"chunks": (BLOCK, 180, 360)} for n in names},
)
g = zarr.open_group(out, mode="r+")


def block_start(i):
    """Index of the start of the 5-day block that holds time index i."""
    return max(i0 + ((i - i0) // BLOCK) * BLOCK, 0)


def one(c):
    # One storage chunk per task: the 5-day blocks are offset from the chunk grid, and two threads writing parts of
    # the same chunk lose each other's data (the first build did this and left a third of the steps unwritten).
    a, b = c * BLOCK, min((c + 1) * BLOCK, nt)
    skin = e["surface_temperature"].isel(time=slice(a, b)).values.astype("float32")
    of = e["ocean_fraction"].isel(time=slice(a, b)).values.astype("float32")
    assert (
        np.isfinite(skin).all()
        and np.isfinite(of).all()
        and of.min() >= -1e-6
        and of.max() <= 1 + 1e-6
    )
    starts_here = [block_start(i) for i in range(a, b)]
    ssts = {
        j: e["sea_surface_temperature"].isel(time=j).values.astype("float32")
        for j in sorted(set(starts_here))
    }
    sst = np.stack([ssts[j] for j in starts_here])
    ok = np.isfinite(sst)
    ts = np.where(ok, of * np.where(ok, sst, 0.0) + (1 - of) * skin, skin).astype(
        "float32"
    )
    held = np.where(ok, sst, np.float32(FILL)).astype("float32")
    assert np.isfinite(ts).all() and np.isfinite(held).all()
    g["surface_temperature"][a:b] = ts
    g[NEW][a:b] = held
    open_ = ok & (of > 0.99)
    return float((ts - skin)[open_].mean()), int(ok[0].sum())


n_chunks = int(np.ceil(nt / BLOCK))
with ThreadPoolExecutor(96) as p:
    for k, (d, n) in enumerate(p.map(one, range(n_chunks))):
        if k % 500 == 0:
            print(
                k,
                n_chunks,
                str(times[k * BLOCK]),
                "open-ocean new minus skin",
                round(d, 3),
                "cells with SST",
                n,
                flush=True,
            )
zarr.consolidate_metadata(out)
c = xr.open_zarr(out)
print(c)
print(
    str(c.time.values[0]),
    str(c.time.values[-1]),
    float(c.surface_temperature.isel(time=100000).mean()),
    float(c[NEW].isel(time=100000).mean()),
)
print("BUILD_DONE")
