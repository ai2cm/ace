# ruff: noqa
# mypy: ignore-errors
"""ERA5/ERA5T surface wind stress on the 1deg F90 grid, 6-hourly, in the training convention.

eastward/northward_surface_wind_stress = -(mean turbulent + mean gravity-wave surface stress), mean of the six hourly
means ending at each 00/06/12/18Z stamp, conservatively regridded: the 2026-03-19 ERA5 1deg store's eastward_surface_stress
(scripts/era5 pipeline) with the sign of the ace2p5-extra store. Hourly fields from ARCO-ERA5 (public).
    python build_era5_stress.py <out.zarr> <first stamp> <last stamp>     e.g. 2026-05-03T18 2026-12-03T18
"""

import concurrent.futures as cf, importlib.util, sys, time
import numpy as np, pandas as pd, xarray as xr

spec = importlib.util.spec_from_file_location(
    "era5_pipeline",
    "/home/troya/ace-ufs-jointpairs/scripts/era5/pipeline/xr-beam-pipeline.py",
)
P = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P)
out, t0, t1 = sys.argv[1:4]
V = [
    f"mean_{d}_{k}_surface_stress"
    for d in ("eastward", "northward")
    for k in ("turbulent", "gravity_wave")
]
ds = xr.open_zarr(
    P.URL_FULL_37, chunks=None, storage_options={"token": "anon"}, consolidated=True
)[V]
print("ERA5T valid to", ds.attrs.get("valid_time_stop_era5t"), flush=True)
stamps = pd.date_range(t0, t1, freq="6h")


def one(T):
    for k in range(5):
        try:
            h = ds.sel(
                time=pd.date_range(T - pd.Timedelta(hours=5), T, freq="1h")
            ).load()
            break
        except Exception as e:
            if k == 4:
                raise
            time.sleep(5)
    assert np.isfinite(h[V[0]].values).all(), T
    m = h.mean("time")
    return xr.Dataset({"e": m[V[0]] + m[V[1]], "n": m[V[2]] + m[V[3]]})


P._get_regridder("F90")
res = []
t_start = time.time()
with cf.ThreadPoolExecutor(12) as ex:
    for i, m in enumerate(ex.map(one, stamps)):
        r = P._regrid(m, "F90", keep_attrs=False)
        res.append((-r.e.values.astype("float32"), -r.n.values.astype("float32")))
        if i == 0:
            lat, lon = r.latitude.values, r.longitude.values
        if i % 40 == 0:
            print(
                i, len(stamps), stamps[i], f"{time.time() - t_start:.0f}s", flush=True
            )
o = xr.Dataset(
    {
        "eastward_surface_wind_stress": (
            ("time", "latitude", "longitude"),
            np.stack([a for a, _ in res]),
        ),
        "northward_surface_wind_stress": (
            ("time", "latitude", "longitude"),
            np.stack([b for _, b in res]),
        ),
    },
    coords={"time": stamps, "latitude": lat, "longitude": lon},
)
o.to_zarr(out, mode="w")
print("done", out, dict(o.sizes))
