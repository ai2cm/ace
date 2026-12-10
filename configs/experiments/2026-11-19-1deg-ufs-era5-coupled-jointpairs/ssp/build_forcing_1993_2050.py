# mypy: ignore-errors
# ruff: noqa: E501
"""Forcing stores for a historical + SSP2-4.5 coupled run of the 1deg UFS + ERA5 SamudrACE, 1993 to 2050.

Atmosphere store (6-hourly, 1993-01-01T00 .. 2050-12-31T18), one continuous record:
  DSWRFtoa        ERA5 store to 2014-12-31T18, the CM4 SSP2-4.5 ACE forcing store (ERA5 2015-2025 tiled) after
  carbon_dioxide  ppmv = global_mean_co2 * 1e6 of the same two stores (observed, then CM4 SSP2-4.5)
  land_fraction   the UFS/MOM6 one the coupled model trains with; lake_fraction from the earlier SSP extra store;
  HGTsfc          ERA5 store
Ocean store (5-daily from the start stamp): the statics, hfgeou and zero placeholder of the earlier SSP2-4.5 ocean
forcing store on a new time axis.

    python build_forcing_1993_2050.py <out dir> <earlier ace2p5_ssp245_forcing.zarr> <earlier ocean_forcing_ssp245.zarr>
"""

import sys

import numpy as np
import pandas as pd
import xarray as xr

OUT, EXTRA, OCEAN = sys.argv[1:4]
GCS = "gs://vcm-ml-intermediate/"
SPLIT = "2015-01-01T00"
START, N_STEPS = "1993-01-05T18", 4230

era5 = xr.open_zarr(GCS + "2026-03-19-era5-1deg-8layer-1940-2025.zarr")
ssp = xr.open_zarr(GCS + "2026-04-07-cm4-ssp245-ACE-forcing-dataset.zarr")
extra = xr.open_zarr(EXTRA)
a = era5[["DSWRFtoa", "global_mean_co2"]].sel(
    time=slice("1993-01-01T00", "2014-12-31T18")
)
b = ssp[["DSWRFtoa", "global_mean_co2"]].sel(time=slice(SPLIT, "2050-12-31T18"))
assert np.allclose(a.latitude, b.latitude) and np.allclose(a.longitude, b.longitude)
ds = xr.concat([a, b.assign_coords(latitude=a.latitude, longitude=a.longitude)], "time")
times = pd.DatetimeIndex(ds.time.values)
assert (np.diff(times.values) == np.timedelta64(6, "h")).all(), "time axis has gaps"
co2 = ds.global_mean_co2.load()
last_obs, first_ssp = (
    float(co2.sel(time="2014-12-31T18")),
    float(co2.sel(time="2015-01-20T00")),
)
print(
    f"CO2 at the join: ERA5 store 2014-12-31 {last_obs * 1e6:.2f} ppm, SSP store 2015-01-20 {first_ssp * 1e6:.2f} ppm"
)
co2 = co2.interpolate_na("time").bfill(
    "time"
)  # the SSP store's CO2 is NaN for its first 62 steps
assert not np.isnan(co2).any()
out = xr.Dataset(
    {
        "DSWRFtoa": ds.DSWRFtoa.astype("float32").chunk(
            {"time": 120, "latitude": 180, "longitude": 360}
        ),
        "carbon_dioxide": (co2 * 1e6).astype("float32"),
        "land_fraction": extra.land_fraction.load(),
        "lake_fraction": extra.lake_fraction.load(),
        "HGTsfc": era5.HGTsfc.load(),
    }
)
for v in out.variables.values():
    v.encoding = {}
out.to_zarr(
    f"{OUT}/atmos_forcing_hist_ssp245_1993_2050.zarr", mode="w", consolidated=True
)
print("atmosphere store", dict(out.sizes), str(times[0]), str(times[-1]))

old = xr.open_zarr(OCEAN).load()
t = pd.date_range(START, periods=N_STEPS + 2, freq="5D")
static = old.drop_vars("ocean_forcing_placeholder").drop_vars("time")
oc = static.assign(
    ocean_forcing_placeholder=(
        ("time", "lat", "lon"),
        np.zeros((len(t), old.sizes["lat"], old.sizes["lon"]), "float32"),
    )
).assign_coords(time=t)
for v in oc.variables.values():
    v.encoding = {}
oc.chunk({"time": 600}).to_zarr(
    f"{OUT}/ocean_forcing_hist_ssp245_1993_2050.zarr", mode="w", consolidated=True
)
print("ocean store", dict(oc.sizes), str(t[0]), str(t[-1]))
