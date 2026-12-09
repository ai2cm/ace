# ruff: noqa
# mypy: ignore-errors
"""ERA5 10 m zonal wind, 6-hourly, 6S-6N 120E-80W, monthly means from ARCO-ERA5 (public GCS) -> era5_u10_eq_monthly.nc"""

import numpy as np, pandas as pd, xarray as xr, dask

ds = xr.open_zarr(
    "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3",
    chunks=None,
    storage_options={"token": "anon"},
    consolidated=True,
)
print(
    "valid to",
    ds.attrs.get("valid_time_stop"),
    ds.attrs.get("valid_time_stop_era5t"),
    flush=True,
)
u = ds["10m_u_component_of_wind"]
last = pd.Timestamp(
    ds.attrs.get("valid_time_stop_era5t", ds.attrs.get("valid_time_stop"))
)
out = []
for p in list(pd.period_range("2022-06", "2024-12", freq="M")) + list(
    pd.period_range("2026-03", "2026-11", freq="M")
):
    t = pd.date_range(p.start_time, min(p.end_time, last), freq="6h")
    if len(t) < 60:
        print("skip", p)
        continue
    m = (
        u.sel(time=t)
        .sel(latitude=slice(6, -6), longitude=slice(120, 280))
        .load()
        .mean("time")
    )
    out.append(m.expand_dims(ym=[str(p)]))
    print(p, len(t), float(m.sel(longitude=slice(160, 210)).mean()), flush=True)
xr.concat(out, "ym").to_netcdf("era5_u10_eq_monthly.nc")
print("done")
