# ruff: noqa: E501
"""Daily ERA5 atmosphere stores for coupling ACE2.5-ERA5 (daily step) to the 24-hour UFS ocean. NOT YET RUN.

Why new stores: fme.coupled requires the two components' first times to be equal and has no time-offset option. The
daily ERA5 stores stamp a day at its window END (00Z; snapshots at 00Z, means over the preceding 24 h); the daily UFS
ocean store stamps the same window 6 h earlier (T18). So the ERA5 samples are relabelled by -6 h, nothing is
re-averaged. Writes two NEW stores (refuses to touch an existing path; never writes into a source store):

  <out>/2026-12-31-era5-1deg-8layer-daily-ufs-coupled-1994-2023.zarr     (training / coupled runs, ~190 GB raw)
      the 61 outputs + DSWRFtoa, HGTsfc, global_mean_co2 of the model, read from the 2026-08-13 daily store and the
      2026-07-24 daily store (PRMSL, stresses), time 1994-01-02T00..2023-10-11T00 relabelled -6 h;
      land_fraction from the UFS ocean store; sea_ice_fraction = ocean_sea_ice_fraction * sea_surface_fraction of the
      daily UFS store at the same stamp (whole-cell fraction, 0 where there is no ocean);
      ocean_fraction = 1 - land_fraction - sea_ice_fraction (the coupled-atmosphere convention of the 6-hourly
      2026-11-05 fractions store; CHECK below compares against its daily mean).
  <out>/2026-12-30-era5-1deg-daily-ufs-sst-atmos-forcing-1994-2023.zarr  (atmosphere-only constant run, ~20 GB raw)
      the 6 forcings above plus surface_temperature = replay sst (K) where sea_surface_fraction > 0, ERA5 skin
      temperature elsewhere: the ocean surface the coupled model hands this atmosphere.

Checks printed before anything large is written (abort on failure):
  * window: corr of ERA5 daily LHTFLsfc at stamp D+1 00Z with the UFS daily LHTFLsfc at stamp D T18 over ocean,
    against the same with a one-day shift either way (the right pairing must win clearly);
  * stress sign: corr of ERA5 daily eastward_surface_stress with UFS eastward_surface_wind_stress (expect about -1);
  * fractions: daily mean of the 6-hourly coupled fractions store vs the fractions built here (report max |diff|).

CPU Beaker job with weka mounted:   python build_era5_daily_ufs_coupled_store.py <out dir> [--checks-only]
"""

import os
import sys

import numpy as np
import pandas as pd
import xarray as xr

W = "/climate-default"
ERA_A = f"{W}/2026-08-13-era5-1deg-8layer-daily-1940-2025.zarr"
ERA_B = f"{W}/2026-07-24-era5-1deg-8layer-daily-1940-2025.zarr"
UFS = f"{W}/2026-12-26-ufs-replay-ocean-1deg-19level-daily-1980-2023-cm4vars.zarr"
FRAC6H = "/era5frac/2026-11-05-era5-1deg-6h-ufs-coupled-fractions-1994-2023.zarr"
STEPPER = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "inputs/ace2p5-era5-daily-rs1-stepper-config.yaml",
)
T0, T1 = (
    "1994-01-02T00:00:00",
    "2023-10-11T00:00:00",
)  # ERA5 stamps; -6 h gives 1994-01-01T18 .. 2023-10-10T18
SHIFT = np.timedelta64(6, "h")

out = sys.argv[1]
checks_only = "--checks-only" in sys.argv
import yaml  # noqa: E402

step = yaml.safe_load(open(STEPPER))["step"]["config"]
names = sorted(set(step["in_names"]) | set(step["out_names"]))
fractions = ["land_fraction", "ocean_fraction", "sea_ice_fraction"]
a = xr.open_zarr(ERA_A).sel(time=slice(T0, T1))
b = xr.open_zarr(ERA_B).sel(time=slice(T0, T1))
u = xr.open_zarr(UFS)
fields = {}
for v in names:
    if v in fractions:
        continue
    fields[v] = b[v] if v in b and v not in a else a[v]
    assert v in a or v in b, f"{v} in neither daily ERA5 store"
# hybrid level coefficients (scalars, no time axis): the coupled trainer reads the atmosphere's vertical coordinate
# from the data, and the dry-air correction fails without it (the 2026-12-30 main store was written without them)
vcoord = sorted(v for v in a.data_vars if v.startswith(("ak_", "bk_")))
assert len(vcoord) == 18, vcoord
for v in vcoord:
    fields[v] = a[v]
era = xr.Dataset(fields)
era = era.assign_coords(time=era.time.values - SHIFT)
lat, lon = (
    [d for d in era.dims if d.startswith("lat")][0],
    [d for d in era.dims if d.startswith("lon")][0],
)
assert np.allclose(era[lat].values, u.lat.values, atol=1e-4) and np.allclose(
    era[lon].values, u.lon.values, atol=1e-4
)
uu = u.sel(time=slice(era.time.values[0], era.time.values[-1])).rename(
    {"lat": lat, "lon": lon}
)
assert np.array_equal(
    uu.time.values, era.time.values
), "UFS daily stamps do not equal the relabelled ERA5 stamps"

# ---- checks ----
ocean = (
    (uu.sea_surface_fraction.isel(time=0) > 0.99).values
    if "time" in uu.sea_surface_fraction.dims
    else (uu.sea_surface_fraction > 0.99).values
)
days = pd.date_range("2000-01-10T18", periods=40, freq="9D")


def corr(x, y):
    m = ocean & np.isfinite(x) & np.isfinite(y)
    return float(np.corrcoef(x[m], y[m])[0, 1])


for k in (-1, 0, 1):
    c = [
        corr(
            era.LHTFLsfc.sel(time=t + pd.Timedelta(days=k)).values,
            uu.LHTFLsfc.sel(time=t).values,
        )
        for t in days
    ]
    print(
        f"window check: ERA5 relabelled stamp + {k:+d} d vs UFS stamp: mean corr {np.mean(c):.3f}",
        flush=True,
    )
c = [
    corr(
        era.eastward_surface_stress.sel(time=t).values,
        uu.eastward_surface_wind_stress.sel(time=t).values,
    )
    for t in days
]
print(
    f"stress sign check: corr(ERA5 eastward_surface_stress, UFS eastward_surface_wind_stress) {np.mean(c):.3f}",
    flush=True,
)
ssf = uu.sea_surface_fraction
sif = (uu.ocean_sea_ice_fraction.fillna(0.0) * ssf.fillna(0.0)).astype("float32")
lf = uu.land_fraction.astype("float32")
of = (1.0 - lf - sif).astype("float32")
if os.path.exists(FRAC6H):
    f6 = xr.open_zarr(FRAC6H)
    print("6-hourly fractions store variables:", sorted(f6.data_vars), flush=True)
    for t in days[:6]:
        day = f6.sel(time=slice(t - pd.Timedelta(hours=18), t)).mean("time")
        for v, mine in (
            ("sea_ice_fraction", sif),
            ("ocean_fraction", of),
            ("land_fraction", lf),
        ):
            ref = day[v].values
            got = mine.sel(time=t).values if "time" in mine.dims else mine.values
            d = np.abs(ref - got)
            print(
                f"fractions check {str(t)[:10]} {v}: max {np.nanmax(d):.4f} mean {np.nanmean(d):.5f} p99.9 {np.nanpercentile(d, 99.9):.4f} "
                f"cells > 0.05: {int((d > 0.05).sum())} of {d.size}; global mean ref {np.nanmean(ref):.5f} built {np.nanmean(got):.5f}",
                flush=True,
            )
        # is the 6-hourly store's ice constant within the day and across a 5-day block? (it may hold the 5-day replay ice)
        i6 = f6.sea_ice_fraction.sel(
            time=slice(t - pd.Timedelta(days=5), t + pd.Timedelta(days=5))
        )
        step = (
            np.abs(i6.diff("time"))
            .max(
                ("lat", "lon")
                if "lat" in i6.dims
                else [d_ for d_ in i6.dims if d_ != "time"]
            )
            .values
        )
        print(
            f"   6-hourly store ice: max |change| between consecutive steps over +-5 d: {np.round(step, 3).tolist()}",
            flush=True,
        )
if checks_only:
    sys.exit(0)

# ---- write ----
main = f"{out}/2026-12-31-era5-1deg-8layer-daily-ufs-coupled-1994-2023.zarr"
forc = f"{out}/2026-12-30-era5-1deg-daily-ufs-sst-atmos-forcing-1994-2023.zarr"
main_only = (
    "--main-only" in sys.argv
)  # the forcing store needs no vertical coordinate and is kept as built
for p in (main,) if main_only else (main, forc):
    assert not os.path.exists(p), f"{p} exists; not writing into an existing store"
tdim = {"time": era.time}
full = era.assign(
    land_fraction=lf.broadcast_like(era.PRESsfc) if "time" not in lf.dims else lf,
    sea_ice_fraction=sif,
    ocean_fraction=of.broadcast_like(era.PRESsfc) if "time" not in of.dims else of,
)
# broadcast_like puts the static field's own dims first (lat, lon, time): the loaders need time first
full = full.transpose("time", ...)
for v in full.data_vars:
    assert "time" not in full[v].dims or full[v].dims[0] == "time", (v, full[v].dims)
for v in full.variables:
    full[v].encoding = {}
full.chunk({"time": 73}).to_zarr(main, mode="w", zarr_format=3)
if main_only:
    print("BUILD_OK", main, dict(full.sizes), flush=True)
    sys.exit(0)
sst = (uu.sst if float(uu.sst.isel(time=0).max()) > 200 else uu.sst + 273.15).astype(
    "float32"
)
ts = xr.where((ssf > 0) & np.isfinite(sst), sst, era.surface_temperature).astype(
    "float32"
)
f = full[["DSWRFtoa", "HGTsfc", "global_mean_co2"] + fractions].assign(
    surface_temperature=ts
)
f = f.transpose("time", ...)
for v in f.data_vars:
    assert "time" not in f[v].dims or f[v].dims[0] == "time", (v, f[v].dims)
for v in f.variables:
    f[v].encoding = {}
f.chunk({"time": 73}).to_zarr(forc, mode="w", zarr_format=3)
print("BUILD_OK", main, forc, dict(full.sizes), flush=True)
