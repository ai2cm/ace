# ruff: noqa
# mypy: ignore-errors
"""Forecast U10 anomaly (5S-5N) vs ERA5 2026, by start: Nino4 (160E-150W) and west-central (130E-180)."""

import numpy as np, pandas as pd, xarray as xr, pathlib

W = pathlib.Path("/home/troya/glo12-1deg")
e = xr.open_dataset("era5_u10_eq_monthly.nc")["10m_u_component_of_wind"].sel(
    latitude=slice(5, -5)
)
ym = pd.PeriodIndex(e.ym.values, freq="M")


def eb(lo0, lo1):
    return pd.Series(
        e.sel(longitude=slice(lo0, lo1))
        .weighted(np.cos(np.deg2rad(e.latitude)))
        .mean(("latitude", "longitude"))
        .values,
        index=ym,
    )


def fb(da, lo0, lo1):
    d = da.sel(lat=slice(-5, 5), lon=slice(lo0, lo1))
    return d.weighted(np.cos(np.deg2rad(d.lat))).mean(("lat", "lon"))


for name, lo0, lo1 in (
    ("Nino4 160E-150W", 160, 210),
    ("130E-180", 130, 180),
    ("Nino3.4 170-120W", 190, 240),
):
    s = eb(lo0, lo1)
    b = s["2022-06":"2024-12"]
    clim = b.groupby(b.index.month).mean()
    obs = s["2026"] - clim.reindex(s["2026"].index.month).values
    print(
        f"\n{name}: ERA5 U10 anomaly 2026 (m/s) "
        + " ".join(f"{p.month}:{v:+.2f}" for p, v in obs.items())
    )
    for start in ("2026-04-03", "2026-05-03", "2026-06-02", "2026-07-02", "2026-08-01"):
        ds = xr.open_dataset(
            W / f"fc2026/results/{start}/atmosphere/monthly_mean_predictions.nc"
        )
        vt = pd.DatetimeIndex(ds.valid_time.values[0]).to_period("M")
        keep = ds.counts.values[0] >= 100
        f = fb(ds.UGRD10m, lo0, lo1).values[:, keep][:, :6]
        p = vt[keep][:6]
        a = f - clim.reindex(p.month).values[None]
        print(
            f"  start {start} fc "
            + " ".join(f"{x:+.2f}" for x in a.mean(0))
            + "  | obs "
            + " ".join(f"{obs.get(q, np.nan):+.2f}" for q in p)
        )
