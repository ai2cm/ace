# ruff: noqa: E501
"""Daily twin of the 6-hourly historical + SSP2-4.5 atmosphere forcing store, for the daily-step atmosphere.

Stamps follow the daily coupled store (2026-12-31-era5-1deg-8layer-daily-ufs-coupled-1994-2023.zarr): stamp D T18
holds the mean over the 24 h ending D+1 00Z, here the mean of the 6-hourly stamps D 06Z, 12Z, 18Z and D+1 00Z.
global_mean_co2 (mole fraction) = carbon_dioxide (ppm) * 1e-6, the name and unit this atmosphere was trained with.
HGTsfc and land_fraction are copied.

    python make_daily_atmos_forcing.py <6-hourly store> <out store>
"""

import sys

import numpy as np
import pandas as pd
import xarray as xr

src, out = sys.argv[1], sys.argv[2]
d = xr.open_zarr(src)
t6 = pd.DatetimeIndex(d.time.values)
i0 = t6.get_loc(pd.Timestamp("1994-01-01T06"))
n = (len(t6) - i0) // 4
sel = d.isel(time=slice(i0, i0 + 4 * n))
stamps = pd.DatetimeIndex(sel.time.values[3::4]) - pd.Timedelta(hours=6)
assert (
    stamps[0] == pd.Timestamp("1994-01-01T18")
    and (np.diff(stamps.values) == np.timedelta64(1, "D")).all()
)
sw = sel.DSWRFtoa.coarsen(time=4).mean().assign_coords(time=stamps).astype("float32")
co2 = (
    (sel.carbon_dioxide.coarsen(time=4).mean() * 1e-6)
    .assign_coords(time=stamps)
    .astype("float32")
)
o = xr.Dataset(
    {
        "DSWRFtoa": sw.chunk({"time": 365}),
        "global_mean_co2": co2.load(),
        "HGTsfc": d.HGTsfc.load(),
        "land_fraction": d.land_fraction.load(),
    }
)
o.attrs = {
    "note": "daily means (24 h ending 6 h after the stamp) of "
    + src.rstrip("/").split("/")[-1]
}
for v in o.variables:
    o[v].encoding = {}
o.to_zarr(out, mode="w", zarr_format=3)
c = xr.open_zarr(out)
k = 5000
assert np.allclose(
    c.DSWRFtoa.isel(time=k).values,
    d.DSWRFtoa.isel(time=slice(i0 + 4 * k, i0 + 4 * k + 4)).mean("time").values,
    atol=1e-3,
)
print(
    "ok",
    dict(c.sizes),
    str(c.time.values[0]),
    str(c.time.values[-1]),
    float(c.global_mean_co2[0]),
    float(c.global_mean_co2[-1]),
)
