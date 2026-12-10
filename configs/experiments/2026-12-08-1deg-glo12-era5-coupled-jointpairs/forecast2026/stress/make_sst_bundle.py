# ruff: noqa
# mypy: ignore-errors
"""Forcing bundle for 2026 runs whose atmosphere sees the observed (GLO12) ocean surface: an atmosphere-only test inside
the coupled stepper. ocean_forcing.zarr = the forecast bundle's + sst and ocean_sea_ice_fraction from the GLO12
2026 cm4vars store on the same 5-daily stamps (NaN outside its coverage); the configs set
ocean_stepper_override.prescribed_prognostic_names to those two, so every ocean step's surface output is replaced by
GLO12 before the atmosphere reads it. The ocean interior still runs freely and is not of interest.
    python make_sst_bundle.py <forecast bundle dir> <glo12 2026 cm4vars zarr> <out dir> <start> [<start> ...]
"""

import shutil, sys, pathlib
import numpy as np, pandas as pd, xarray as xr, yaml

src, glo, out = map(pathlib.Path, sys.argv[1:4])
starts = sys.argv[4:]
out.mkdir(parents=True, exist_ok=True)
# not thetao_0: a temperature layer in the forcing batch makes fme derive an ocean heat content from it and fail
NAMES = ["sst", "ocean_sea_ice_fraction"]
o = xr.open_zarr(src / "ocean_forcing.zarr").load()
g = xr.open_zarr(glo, chunks=None)[NAMES].load()
assert np.allclose(g.lat.values, o.lat.values) and np.allclose(
    g.lon.values, o.lon.values
)
for n in NAMES:
    o[n] = g[n].reindex(time=o.time).astype("float32")
last = pd.Timestamp(g.time.values[-1])
for v in o.variables:
    o[v].encoding.pop("chunks", None)
    o[v].encoding.pop("preferred_chunks", None)
o.to_zarr(out / "ocean_forcing.zarr", mode="w")
if not (out / "atmos_forcing.zarr").exists():
    shutil.copytree(src / "atmos_forcing.zarr", out / "atmos_forcing.zarr")
END = pd.Timestamp(
    sys.argv[0] and "2026-11-29T18:00"
)  # same end as the prescribed-stress runs
for d in starts:
    t0 = pd.Timestamp(d + "T18:00")
    n = int((min(END, last) - t0) / pd.Timedelta(days=5))
    n -= n % 2
    assert np.isfinite(
        o.sst.sel(time=slice(t0, t0 + n * pd.Timedelta(days=5)))
        .isel(lat=90, lon=200)
        .values
    ).all()
    for c in ("ocean", "atmos"):
        shutil.copy(src / f"{c}_ic_{d}.nc", out / f"{c}_ic_{d}.nc")
    cfg = yaml.safe_load(open(src / f"config_{d}.yaml"))
    cfg |= {
        "n_coupled_steps": n,
        "coupled_steps_in_memory": 2,
        "ocean_stepper_override": {"prescribed_prognostic_names": NAMES},
    }
    cfg["data_writer"]["atmosphere"]["names"] += [
        "eastward_surface_wind_stress",
        "northward_surface_wind_stress",
        "LHTFLsfc",
        "SHTFLsfc",
        "DSWRFsfc",
        "USWRFsfc",
        "DLWRFsfc",
        "ULWRFsfc",
    ]
    yaml.safe_dump(cfg, open(out / f"config_{d}.yaml", "w"), sort_keys=False)
    print(d, "n_coupled_steps", n, "ends", t0 + n * pd.Timedelta(days=5))
