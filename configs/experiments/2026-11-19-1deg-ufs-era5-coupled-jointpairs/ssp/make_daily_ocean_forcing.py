# ruff: noqa: E501
"""Daily twin of the 5-daily SSP2-4.5 ocean forcing store (static ocean inputs + a zero placeholder on the time axis)."""

import sys

import dask.array as da
import numpy as np
import pandas as pd
import xarray as xr

src, out = sys.argv[1], sys.argv[2]
d = xr.open_zarr(src)
t = pd.date_range(d.time.values[0], d.time.values[-1], freq="1D")
static = d.drop_vars("ocean_forcing_placeholder").drop_vars("time").load()
ph = xr.DataArray(
    da.zeros(
        (len(t), d.sizes["lat"], d.sizes["lon"]),
        dtype="float32",
        chunks=(600, 180, 360),
    ),
    dims=("time", "lat", "lon"),
    coords={"time": t, "lat": d.lat, "lon": d.lon},
    attrs=d.ocean_forcing_placeholder.attrs,
)
o = static.assign(ocean_forcing_placeholder=ph)
o.attrs = dict(d.attrs, note=d.attrs["note"].replace("5-daily", "daily"))
for v in o.variables:
    o[v].encoding = {}
o.to_zarr(out, mode="w", zarr_format=3)  # same format as the 5-daily source store
c = xr.open_zarr(out)
assert len(c.time) == len(t) and set(c.data_vars) == set(d.data_vars)
for v in static.data_vars:
    assert np.array_equal(c[v].values, d[v].values, equal_nan=True), v
print("ok", len(t), str(c.time.values[0]), str(c.time.values[-1]))
