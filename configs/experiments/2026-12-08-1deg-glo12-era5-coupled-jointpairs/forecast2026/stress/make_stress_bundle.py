# ruff: noqa
# mypy: ignore-errors
"""Forcing bundle for 2026 forecasts whose ocean sees the ERA5 surface wind stress (ocean_forcings_from_data).

ocean_forcing.zarr = the forecast bundle's ocean_forcing.zarr + eastward/northward_surface_wind_stress on its 5-daily 18Z
stamps: at stamp T the mean of the 20 six-hourly ERA5 values in (T-5d, T], which is what the coupled stepper hands the ocean
from the atmosphere's own steps (a next-step forcing). Zero outside the ERA5 coverage; runs must stay inside it.
Configs: the forecast configs + ocean_forcings_from_data, n_coupled_steps up to the last covered stamp, the atmosphere's own
stress written out for comparison.
    python make_stress_bundle.py <forecast bundle dir> <era5 6-hourly stress zarr> <out dir> <start> [<start> ...]
"""

import shutil, sys, pathlib
import numpy as np, pandas as pd, xarray as xr, yaml

src, stress, out = map(pathlib.Path, sys.argv[1:4])
starts = sys.argv[4:]
out.mkdir(parents=True, exist_ok=True)
NAMES = ["eastward_surface_wind_stress", "northward_surface_wind_stress"]
o = xr.open_zarr(src / "ocean_forcing.zarr").load()
s = xr.open_zarr(stress)[NAMES].load()
assert np.allclose(s.latitude.values, o.lat.values) and np.allclose(
    s.longitude.values, o.lon.values
)
t6 = pd.DatetimeIndex(s.time.values)
T = pd.DatetimeIndex(o.time.values)
covered = []
for n in NAMES:
    a = np.zeros((len(T), o.sizes["lat"], o.sizes["lon"]), "float32")
    for i, t in enumerate(T):
        w = (t6 > t - pd.Timedelta(days=5)) & (t6 <= t)
        if w.sum() == 20:
            a[i] = s[n].values[w].mean(0)
            if n == NAMES[0]:
                covered.append(t)
    o[n] = (("time", "lat", "lon"), a)
assert np.isfinite(o[NAMES[0]].values).all()
print("stress stamps", covered[0], "..", covered[-1], len(covered))
for v in o.variables:
    o[v].encoding.pop("chunks", None)
    o[v].encoding.pop("preferred_chunks", None)
o.to_zarr(out / "ocean_forcing.zarr", mode="w")
if not (out / "atmos_forcing.zarr").exists():
    shutil.copytree(src / "atmos_forcing.zarr", out / "atmos_forcing.zarr")
for d in starts:
    t0 = pd.Timestamp(d + "T18:00")
    assert t0 + pd.Timedelta(days=5) == min(t for t in covered if t > t0), (
        d,
        covered[0],
    )
    n = int((covered[-1] - t0) / pd.Timedelta(days=5))
    n -= n % 2
    for c in ("ocean", "atmos"):
        shutil.copy(src / f"{c}_ic_{d}.nc", out / f"{c}_ic_{d}.nc")
    cfg = yaml.safe_load(open(src / f"config_{d}.yaml"))
    cfg |= {
        "n_coupled_steps": n,
        "coupled_steps_in_memory": 2,
        "ocean_forcings_from_data": NAMES,
    }
    cfg["data_writer"]["atmosphere"]["names"] += NAMES
    yaml.safe_dump(cfg, open(out / f"config_{d}.yaml", "w"), sort_keys=False)
    print(d, "n_coupled_steps", n, "ends", t0 + n * pd.Timedelta(days=5))
