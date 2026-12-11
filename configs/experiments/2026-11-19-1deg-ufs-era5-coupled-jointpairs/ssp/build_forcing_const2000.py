# mypy: ignore-errors
# ruff: noqa: E501
"""Repeating forcing for a 1000-year coupled run at constant year-2000 CO2 (Troy 2026-12-11).

Atmosphere block: 2000-01-01T00 .. 2003-12-31T18 (1461 days, 5844 six-hourly steps, one leap year) of the 1993-2050
forcing store: DSWRFtoa as observed in those four years, carbon_dioxide set to the 2000 annual mean everywhere in
time, statics unchanged. Repeated with n_repeats it stays on the calendar (to within 1 day per ~130 years).
Ocean block: 292 five-day steps (1460 days) from 2000-01-04T18 of the 1993-2050 ocean forcing store (statics,
geothermal flux and a zero placeholder only, so any block repeats seamlessly).

    python build_forcing_const2000.py <dir of the 1993-2050 stores> <out dir>
"""

import sys

import numpy as np
import pandas as pd
import xarray as xr

SRC, OUT = sys.argv[1:3]
a = (
    xr.open_zarr(f"{SRC}/atmos_forcing_hist_ssp245_1993_2050.zarr")
    .sel(time=slice("2000-01-01T00", "2003-12-31T18"))
    .load()
)
assert a.sizes["time"] == 5844
co2 = float(a.carbon_dioxide.sel(time="2000").mean())
a["carbon_dioxide"] = xr.full_like(a.carbon_dioxide, co2)
for v in a.variables:
    a[v].encoding = {}
a.time.encoding = {
    "units": "hours since 2000-01-01 00:00:00",
    "calendar": "proleptic_gregorian",
}
a.chunk({"time": 120}).to_zarr(f"{OUT}/atmos_forcing_const2000_4yr.zarr", mode="w")
o = xr.open_zarr(f"{SRC}/ocean_forcing_hist_ssp245_1993_2050.zarr")
t = pd.DatetimeIndex(o.time.values)
i = int(np.flatnonzero(t >= "2000-01-01")[0])
o = o.isel(time=slice(i, i + 292)).load()
for v in o.variables:
    o[v].encoding = {}
o.time.encoding = {
    "units": "hours since 2000-01-01 00:00:00",
    "calendar": "proleptic_gregorian",
}
o.to_zarr(f"{OUT}/ocean_forcing_const2000_4yr.zarr", mode="w")
print(
    f"CO2 {co2:.2f} ppm; atmosphere {a.time.values[0]} .. {a.time.values[-1]}; ocean {o.time.values[0]} .. {o.time.values[-1]} ({o.sizes['time']} steps)"
)
print("ocean variables", list(o.data_vars), "atmosphere", list(a.data_vars))
