# ruff: noqa
# mypy: ignore-errors
"""Why the spring/summer 2026 starts under-warm: equatorial ocean diagnostics, forecast ens mean vs GLO12, + coupling slope in the free run."""

import glob, pathlib, json
import numpy as np, pandas as pd, xarray as xr

W = pathlib.Path("/home/troya/glo12-1deg")
z = xr.concat(
    [
        xr.open_zarr(p, chunks=None)[["sst", "zos", "thetao_5"]].sel(lat=slice(-6, 6))
        for p in (
            W / "2026-12-08-glo12-ocean-1deg-19level-5day-2022-2025-cm4vars.zarr",
            W / "fc2026/glo12-2026-cm4vars.zarr",
        )
    ],
    "time",
).load()
per = pd.DatetimeIndex(z.time.values).to_period("M")
zm = z.assign_coords(ym=("time", per.astype(str))).groupby("ym").mean()
ym = pd.PeriodIndex(zm.ym.values, freq="M")
base = (ym >= "2022-06") & (ym <= "2024-12")
clim = (
    zm.isel(ym=base).assign_coords(month=("ym", ym[base].month)).groupby("month").mean()
)


def anom(ds, months):
    return (
        ds
        - clim.sel(
            month=xr.DataArray(months, dims=ds.dims[-3] if False else "t")
        ).values
        if False
        else None
    )


BOX = {
    "nino4 sst": ("sst", -5, 5, 160, 210),
    "nino3.4 sst": ("sst", -5, 5, 190, 240),
    "nino3 sst": ("sst", -5, 5, 210, 270),
    "zos WP 2S-2N 130-170E": ("zos", -2, 2, 130, 170),
    "zos CP 2S-2N 170E-140W": ("zos", -2, 2, 170, 220),
    "zos EP 2S-2N 140-90W": ("zos", -2, 2, 220, 270),
    "zos WWV 5S-5N 120E-80W": ("zos", -5, 5, 120, 280),
    "T100m EP 2S-2N 140-90W": ("thetao_5", -2, 2, 220, 270),
    "T100m CP 2S-2N 170E-140W": ("thetao_5", -2, 2, 170, 220),
}


def bx(da, la0, la1, lo0, lo1):
    d = da.sel(lat=slice(la0, la1), lon=slice(lo0, lo1))
    return d.weighted(np.cos(np.deg2rad(d.lat))).mean(("lat", "lon"))


obs = {
    k: pd.Series(
        bx(zm[v], *b).values - bx(clim[v], *b).sel(month=ym.month).values, index=ym
    )
    for k, (v, *b) in BOX.items()
}
out = {}
for start in ("2026-04-03", "2026-05-03", "2026-06-02", "2026-07-02", "2026-08-01"):
    ds = xr.open_dataset(
        W / f"fc2026/results/{start}/ocean/monthly_mean_predictions.nc"
    )
    vt = pd.DatetimeIndex(ds.valid_time.values[0])
    keep = ds.counts.values[0] >= 5
    p = vt.to_period("M")[keep][:7]
    print(
        f"\n=== start {start}: ens mean / observed anomaly (vs GLO12 2022-06..2024-12 clim), months {p[0]}..{p[-1]}"
    )
    out[start] = {}
    for k, (v, *b) in BOX.items():
        f = (
            bx(ds[v].sel(lat=slice(-6, 6)), *b).values[:, keep][:, :7]
            - bx(clim[v], *b).sel(month=p.month).values[None]
        )
        o = np.array([obs[k].get(q, np.nan) for q in p])
        u = "cm" if v == "zos" else "K"
        s = 100 if v == "zos" else 1
        print(
            f"{k:26s} fc  "
            + " ".join(f"{x*s:+6.2f}" for x in f.mean(0))
            + f"  {u}\n{'':26s} obs "
            + " ".join(f"{x*s:+6.2f}" for x in o)
        )
        out[start][k] = {
            "fc": (f.mean(0) * s).round(2).tolist(),
            "obs": (o * s).round(2).tolist(),
            "months": [str(q) for q in p],
        }
json.dump(out, open("ocean_diag.json", "w"), indent=1)
# coupling: taux (5S-5N, 160E-150W) anomaly per K of Nino3.4, monthly, free run 2022-06..2025-12: prediction vs target (ERA5 / GLO12)
print(
    "\n=== free run 2022-06..2025-12: monthly anomalies about each series' own calendar-month mean"
)
for kind in ("target", "predictions"):
    o = xr.open_dataset(W / f"suite/fullrecord/ocean/monthly_mean_{kind}.nc").isel(
        sample=0
    )
    a = xr.open_dataset(W / f"suite/fullrecord/atmosphere/monthly_mean_{kind}.nc").isel(
        sample=0
    )
    t = pd.DatetimeIndex(o.valid_time.values)
    mon = t.month
    n34 = pd.Series(bx(o.sst, -5, 5, 190, 240).values, index=t)
    tx = pd.Series(bx(a.eastward_surface_wind_stress, -5, 5, 160, 210).values, index=t)
    pr = pd.Series(bx(a.PRATEsfc, -5, 5, 160, 210).values * 86400, index=t)
    zw = pd.Series(bx(o.zos, -5, 5, 120, 280).values, index=t)
    da = lambda s: s - s.groupby(s.index.month).transform("mean")
    n, x, r = da(n34), da(tx), da(pr)
    print(
        f"{kind:12s} sd N34 {n.std():.2f} K | taux(Nino4) sd {x.std()*1e3:.1f} mPa, slope {np.polyfit(n, x, 1)[0]*1e3:+.1f} mPa/K, r {np.corrcoef(n, x)[0,1]:+.2f} | precip(Nino4) slope {np.polyfit(n, r, 1)[0]:+.2f} mm/d/K r {np.corrcoef(n, r)[0,1]:+.2f} | mean taux {tx.mean()*1e3:+.1f} mPa"
    )
