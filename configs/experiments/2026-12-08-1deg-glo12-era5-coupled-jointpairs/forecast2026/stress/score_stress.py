# ruff: noqa
# mypy: ignore-errors
"""Prescribed-ERA5-wind-stress forecasts vs the coupled control vs GLO12: ensemble-mean anomalies by month."""

import json, pathlib, sys
import numpy as np, pandas as pd, xarray as xr
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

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
BOX = {
    "Niño 3.4 SST (K)": ("sst", -5, 5, 190, 240, 1),
    "Niño 3 SST (K)": ("sst", -5, 5, 210, 270, 1),
    "East Pacific sea level, 2S-2N 140-90W (cm)": ("zos", -2, 2, 220, 270, 100),
    "West Pacific sea level, 2S-2N 130-170E (cm)": ("zos", -2, 2, 130, 170, 100),
    "East Pacific 100 m temperature (K)": ("thetao_5", -2, 2, 220, 270, 1),
}


def bx(da, la0, la1, lo0, lo1):
    d = da.sel(lat=slice(la0, la1), lon=slice(lo0, lo1))
    return d.weighted(np.cos(np.deg2rad(d.lat))).mean(("lat", "lon"))


obs = {
    k: pd.Series(
        (bx(zm[v], *b).values - bx(clim[v], *b).sel(month=ym.month).values) * s,
        index=ym,
    )
    for k, (v, *b, s) in BOX.items()
}
starts = sys.argv[1:] or ["2026-05-03", "2026-06-02", "2026-07-02"]
out = {}
fig, axes = plt.subplots(
    len(starts), len(BOX), figsize=(4.3 * len(BOX), 3.3 * len(starts)), squeeze=False
)
for r, start in enumerate(starts):
    out[start] = {}
    runs = {
        "coupled (control)": W / f"fc2026/results/{start}",
        "ERA5 wind stress to ocean": W / f"fc2026/results_stress/{start}",
    }
    for c, (k, (v, *b, s)) in enumerate(BOX.items()):
        ax = axes[r, c]
        out[start][k] = {}
        for (lab, d), col in zip(runs.items(), ("#7b2d8b", "#1a9641")):
            ds = xr.open_dataset(d / "ocean/monthly_mean_predictions.nc")
            vt = pd.DatetimeIndex(ds.valid_time.values[0])
            keep = (ds.counts.values[0] >= 5) & (vt <= pd.Timestamp("2026-11-30"))
            p = vt.to_period("M")[keep]
            f = (
                bx(ds[v].sel(lat=slice(-6, 6)), *b).values[:, keep]
                - bx(clim[v], *b).sel(month=p.month).values[None]
            ) * s
            x = p.to_timestamp() + pd.Timedelta(days=14)
            ax.fill_between(x, f.min(0), f.max(0), color=col, alpha=0.15, lw=0)
            ax.plot(x, f.mean(0), color=col, lw=2, label=lab)
            out[start][k][lab] = dict(zip(map(str, p), f.mean(0).round(2).tolist()))
        o = obs[k]["2026-04":"2026-11"]
        ax.plot(
            o.index.to_timestamp() + pd.Timedelta(days=14),
            o.values,
            "k",
            lw=2,
            label="GLO12 (observed)",
        )
        out[start][k]["observed"] = {str(q): round(float(x), 2) for q, x in o.items()}
        ax.axvline(pd.Timestamp(start), color="0.5", ls=":", lw=0.8)
        ax.grid(alpha=0.25)
        ax.tick_params(axis="x", rotation=45, labelsize=7)
        if r == 0:
            ax.set_title(k, fontsize=9)
        if c == 0:
            ax.set_ylabel(f"start {start}", fontsize=9)
    axes[r, 0].legend(fontsize=7)
    print(f"\n=== start {start}")
    for k in BOX:
        mo = list(out[start][k]["coupled (control)"])
        print(f"{k}\n   months   " + " ".join(f"{m[5:]:>6s}" for m in mo))
        for lab in ("coupled (control)", "ERA5 wind stress to ocean", "observed"):
            print(
                f"   {lab[:8]:8s} "
                + " ".join(
                    f"{out[start][k][lab].get(m, float('nan')):+6.2f}" for m in mo
                )
            )
fig.suptitle(
    "2026 forecasts with the observed (ERA5) wind stress given to the ocean, vs the coupled control (ensemble mean and range, 8 members)",
    fontsize=11,
)
fig.tight_layout()
fig.savefig(W / "fc2026/diag/stress_experiment.png", dpi=130)
json.dump(out, open(W / "fc2026/diag/stress_experiment.json", "w"), indent=1)
print("saved")
