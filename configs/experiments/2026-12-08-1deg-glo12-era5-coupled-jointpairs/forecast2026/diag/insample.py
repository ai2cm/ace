# ruff: noqa
# mypy: ignore-errors
import numpy as np, pandas as pd, xarray as xr, pathlib

W = pathlib.Path("/home/troya/glo12-1deg")


def bx(da, la0, la1, lo0, lo1):
    d = da.sel(lat=slice(la0, la1), lon=slice(lo0, lo1))
    return d.weighted(np.cos(np.deg2rad(d.lat))).mean(("lat", "lon"))


# training-range extremes of the observed indices (monthly, raw values) vs 2026
o = xr.open_dataset(W / "suite/fullrecord/ocean/monthly_mean_target.nc").isel(sample=0)
t = pd.DatetimeIndex(o.valid_time.values)
tr = t <= "2024-12-31"
z26 = xr.open_zarr(W / "fc2026/glo12-2026-cm4vars.zarr", chunks=None)
for k, (v, *b) in {
    "nino3.4 sst": ("sst", -5, 5, 190, 240),
    "nino3 sst": ("sst", -5, 5, 210, 270),
    "zos EP": ("zos", -2, 2, 220, 270),
    "zos WP": ("zos", -2, 2, 130, 170),
    "T100m EP": ("thetao_5", -2, 2, 220, 270),
}.items():
    s = bx(o[v], *b).values
    s26 = bx(z26[v], *b).to_series()
    s26 = s26.groupby(pd.DatetimeIndex(s26.index).to_period("M")).mean()
    print(
        f"{k:12s} training 2022-06..2024-12 monthly min/max {s[tr].min():8.3f} {s[tr].max():8.3f} | 2026 by month: "
        + " ".join(f"{x:.2f}" for x in s26.values)
    )
# in-sample: 2023 starts
for g, lab in (("g2", "2023 spring"), ("g3", "2023 summer")):
    p = xr.open_dataset(
        W / f"suite/hindcast-calib-2023-2024-{g}/ocean/monthly_mean_predictions.nc"
    )
    q = xr.open_dataset(
        W / f"suite/hindcast-calib-2023-2024-{g}/ocean/monthly_mean_target.nc"
    )
    for s0 in np.unique(p.init_time.values):
        i = np.where(p.init_time.values == s0)[0]
        for k, (v, *b) in {
            "nino3.4 sst": ("sst", -5, 5, 190, 240),
            "zos EP cm": ("zos", -2, 2, 220, 270),
            "T100m EP": ("thetao_5", -2, 2, 220, 270),
        }.items():
            sc = 100 if v == "zos" else 1
            f = bx(p[v].isel(sample=i), *b).values.mean(0) * sc
            ob = bx(q[v].isel(sample=i[:1]), *b).values[0] * sc
            print(
                f"in-sample start {str(s0)[:10]} {k:12s} fc-obs by month: "
                + " ".join(f"{x:+.2f}" for x in (f - ob))
                + f" | obs change m1->m6 {ob[5]-ob[0]:+.2f}, fc {f[5]-f[0]:+.2f}"
            )
