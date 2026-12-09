# ruff: noqa
# mypy: ignore-errors
"""ERA5 1deg monthly climatology 1991-2020 (TMP2m, PRATEsfc, frozen precip if present) from the 6-hourly store; also the yearly monthly means (for the interannual sd)."""

import numpy as np, xarray as xr, dask

e = xr.open_zarr("gs://vcm-ml-intermediate/2026-03-19-era5-1deg-8layer-1940-2025.zarr")
names = [v for v in ("TMP2m", "PRATEsfc", "total_frozen_precipitation_rate") if v in e]
print(names, flush=True)
out = []
with dask.config.set(scheduler="threads", num_workers=48):
    for y in range(1991, 2021):
        d = e[names].sel(time=str(y)).resample(time="1MS").mean().compute()
        out.append(d)
        print(y, flush=True)
m = xr.concat(out, "time").rename({"latitude": "lat", "longitude": "lon"})
m.to_netcdf("era5_1deg_monthly_1991-2020.nc")
print("done", dict(m.sizes))
