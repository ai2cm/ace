# ruff: noqa
# mypy: ignore-errors
"""Shared forcing stores for 1deg GLO12 + ERA5 (ACE2.5) coupled forecasts started in 2026.

atmos_forcing.zarr (6-hourly, 2025-12-24T18 .. 2028-01-01T18): DSWRFtoa = calendar (month, day, hour) climatology of the
ERA5 1deg store 2016-2024; carbon_dioxide (ppmv) = ERA5 global_mean_co2 x 1e6, linearly extrapolated from its last two
years; HGTsfc (ERA5 store), lake_fraction (CM4 static map, as the ace2p5-extra store), land_fraction and
sea_surface_fraction (GLO12 1deg statics, as the coupled fractions store).
ocean_forcing.zarr (5-daily 18Z stamps on the training grid): the GLO12 cm4vars statics + a zero placeholder.
    python make_forcing_1deg.py <glo12 cm4vars zarr> <out dir>          (env fme)
"""

import sys

import numpy as np
import pandas as pd
import xarray as xr

src, out = sys.argv[1:3]
ERA = "gs://vcm-ml-intermediate/2026-03-19-era5-1deg-8layer-1940-2025.zarr"
CM4 = "gs://vcm-ml-intermediate/2026-06-19-CM4-piControl-atmosphere-land-1deg-8layer-200yr.zarr"
T0, T1 = "2025-12-24T18:00", "2028-01-01T18:00"
era = xr.open_zarr(ERA)
g = xr.open_zarr(src, chunks=None)
lat, lon = g.lat.values, g.lon.values
assert np.allclose(era.latitude.values, lat) and np.allclose(era.longitude.values, lon)
times = pd.date_range(T0, T1, freq="6h")
toa = era.DSWRFtoa.sel(time=slice("2016-01-01", "2024-12-31T18")).load()
key = toa.time.dt.month * 10000 + toa.time.dt.day * 100 + toa.time.dt.hour
clim = toa.groupby(key.rename("mdh")).mean("time")
want = times.month * 10000 + times.day * 100 + times.hour
dsw = clim.sel(mdh=np.asarray(want)).values.astype("float32")
assert np.isfinite(dsw).all()
co2 = era.global_mean_co2.load() * 1e6
co2 = co2.where(np.isfinite(co2), drop=True)
last = pd.Timestamp(co2.time.values[-1])
tail = co2.sel(time=slice(last - pd.Timedelta(days=730), last))
x = (pd.DatetimeIndex(tail.time.values) - last) / pd.Timedelta(days=1)
slope, icpt = np.polyfit(np.asarray(x, dtype=float), tail.values, 1)
dt = np.asarray((times - last) / pd.Timedelta(days=1), dtype=float)
cd = np.where(
    dt > 0,
    icpt + slope * dt,
    np.interp(
        dt,
        np.asarray(
            (pd.DatetimeIndex(co2.time.values) - last) / pd.Timedelta(days=1),
            dtype=float,
        ),
        co2.values,
    ),
).astype("float32")
print(
    "CO2 ppmv: store last %.2f at %s, slope %.3f/yr, forcing %.2f .. %.2f"
    % (float(co2[-1]), last.date(), slope * 365.25, cd[0], cd[-1]),
    flush=True,
)
lake = xr.open_zarr(CM4).lake_fraction.load().values.astype("float32")
D = ("lat", "lon")
ds = xr.Dataset(
    {
        "DSWRFtoa": (
            ("time", *D),
            dsw,
            dict(era.DSWRFtoa.attrs)
            | {"note": "calendar (month, day, hour) climatology 2016-2024"},
        ),
        "carbon_dioxide": (
            ("time",),
            cd,
            {
                "units": "ppmv",
                "long_name": "global mean CO2, extrapolated linearly past the ERA5 store",
            },
        ),
        "HGTsfc": (
            D,
            era.HGTsfc.load().values.astype("float32"),
            dict(era.HGTsfc.attrs),
        ),
        "lake_fraction": (
            D,
            lake,
            {"units": "fraction", "long_name": "lake fraction (CM4 static map)"},
        ),
        "land_fraction": (
            D,
            g.land_fraction.values.astype("float32"),
            {"units": "1", "long_name": "land fraction (GLO12 1deg build)"},
        ),
        "sea_surface_fraction": (
            D,
            g.sea_surface_fraction.values.astype("float32"),
            {"units": "1"},
        ),
    },
    coords={"time": times, "lat": lat, "lon": lon},
)
ds.DSWRFtoa.encoding = {"chunks": (28, 180, 360)}
ds.to_zarr(f"{out}/atmos_forcing.zarr", mode="w", consolidated=True)
chk = era.DSWRFtoa.sel(time=["2025-12-24T18", "2025-12-31T18"]).load().values
print(
    "DSWRFtoa clim vs ERA5 2025-12-24T18 / 12-31T18 rms: %.3f %.3f W/m2 (mean %.1f)"
    % (
        np.sqrt(((dsw[0] - chk[0]) ** 2).mean()),
        np.sqrt(((dsw[28] - chk[1]) ** 2).mean()),
        chk.mean(),
    ),
    flush=True,
)
ot = pd.date_range(T0, T1, freq="5D")
st = g[[v for v in g.data_vars if "time" not in g[v].dims]].load()
for v in st.data_vars:
    st[v].encoding = {}
st.attrs = {}
oc = st.assign_coords(time=ot)
oc["forcing_placeholder"] = (
    ("time", *D),
    np.zeros((len(ot), len(lat), len(lon)), "float32"),
)
oc.to_zarr(f"{out}/ocean_forcing.zarr", mode="w", consolidated=True)
print(
    "wrote",
    out,
    dict(ds.sizes),
    len(ot),
    "ocean stamps",
    str(ot[0]),
    str(ot[-1]),
    flush=True,
)
