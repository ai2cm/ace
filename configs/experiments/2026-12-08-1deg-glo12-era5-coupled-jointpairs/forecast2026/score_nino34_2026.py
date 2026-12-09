# ruff: noqa
# mypy: ignore-errors
"""Nino3.4 plumes of the 2026 1deg SamudrACE-GLO12 forecasts, by start, in the CPC 1991-2020 base.

Anomaly = box-mean SST (5S-5N, 190-240E) minus the GLO12 1deg 2022-06..2024-12 calendar-month climatology, plus the CPC
ERSSTv5 mean anomaly over those same months (moves it to the 1991-2020 base). Observed = GLO12 itself (through Nov 2026),
same treatment; CPC printed for the months it has.   python score_nino34_2026.py     (env fme)
"""

import glob, json, pathlib
import numpy as np, pandas as pd, xarray as xr
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

W = pathlib.Path("/home/troya/glo12-1deg")
cpc = pd.read_csv(
    "/home/troya/operational-ic/seas5/cpc_ersst5_nino34_91-20.txt", sep=r"\s+"
)
cpc.columns = ["YR", "MON", "n12", "a12", "n3", "a3", "n4", "a4", "n34", "a34"]


def box(da):
    d = da.sel(lat=slice(-5, 5), lon=slice(190, 240))
    w = np.cos(np.deg2rad(d.lat))
    return d.weighted(w).mean(("lat", "lon"))


g = xr.concat(
    [
        box(xr.open_zarr(p, chunks=None).sst)
        for p in (
            W / "2026-12-08-glo12-ocean-1deg-19level-5day-2022-2025-cm4vars.zarr",
            W / "fc2026/glo12-2026-cm4vars.zarr",
        )
    ],
    "time",
).load()
gm = g.to_series()
gm.index = pd.DatetimeIndex(gm.index)
n_per = gm.groupby(gm.index.to_period("M")).count()
gm = gm.groupby(gm.index.to_period("M")).mean()[n_per >= 5]
base = gm["2022-06":"2024-12"]
clim = base.groupby(base.index.month).mean()
sel = cpc[((cpc.YR > 2022) | ((cpc.YR == 2022) & (cpc.MON >= 6))) & (cpc.YR <= 2024)]
off = sel.groupby("MON").a34.mean()
anom = lambda val, month: val - clim[month] + off[month]
obs = pd.Series([anom(v, p.month) for p, v in gm.items()], index=gm.index)
print(
    "obs (GLO12-based) 2026:",
    " ".join(f"{p.month}:{v:+.2f}" for p, v in obs["2026"].items()),
)
print(
    "CPC 2026:              ",
    " ".join(f"{int(r.MON)}:{r.a34:+.2f}" for r in cpc[cpc.YR == 2026].itertuples()),
)
res = {}
fig, ax = plt.subplots(figsize=(11, 5.2))
cm = plt.get_cmap("viridis")
dirs = sorted(glob.glob(str(W / "fc2026/results/2026-*")))
for k, d in enumerate(dirs):
    start = pathlib.Path(d).name
    f = pathlib.Path(d) / "ocean/monthly_mean_predictions.nc"
    if not f.exists():
        continue
    ds = xr.open_dataset(f)
    b = box(ds.sst).values
    vt = pd.DatetimeIndex(ds.valid_time.values[0])
    cnt = ds.counts.values[0]
    keep = cnt >= 5
    a = np.stack(
        [
            [anom(b[m, i], vt[i].month) for i in range(len(vt))]
            for m in range(b.shape[0])
        ]
    )[:, keep]
    per = vt[keep].to_period("M")
    mean = a.mean(0)
    win = [
        i
        for i, p in enumerate(per)
        if p in pd.period_range("2026-10", "2026-12", freq="M")
    ]
    res[start] = {
        "members": int(a.shape[0]),
        "months": [str(p) for p in per],
        "ens_mean": mean.round(2).tolist(),
        "ens_min": a.min(0).round(2).tolist(),
        "ens_max": a.max(0).round(2).tolist(),
    }
    if win:
        w = a[:, win].mean(1)
        res[start] |= {
            "OND2026_mean": round(float(w.mean()), 2),
            "OND2026_frac_ge_1p5": round(float((w >= 1.5).mean()), 2),
            "OND2026_frac_ge_1p0": round(float((w >= 1.0).mean()), 2),
        }
    pk = int(np.argmax(mean))
    res[start] |= {"peak": round(float(mean[pk]), 2), "peak_month": str(per[pk])}
    c = cm(k / max(len(dirs) - 1, 1))
    x = per.to_timestamp() + pd.Timedelta(days=14)
    ax.fill_between(x, a.min(0), a.max(0), color=c, alpha=0.13, lw=0)
    ax.plot(x, mean, color=c, lw=1.6, label=f"{start} ({a.shape[0]})")
    print(
        f"{start} n={a.shape[0]:2d} OND26 {res[start].get('OND2026_mean')} P(>=1.5) {res[start].get('OND2026_frac_ge_1p5')} | peak {res[start]['peak']} in {res[start]['peak_month']} | "
        + " ".join(f"{v:+.1f}" for v in mean)
    )
o = obs["2025-10":]
ax.plot(
    o.index.to_timestamp() + pd.Timedelta(days=14),
    o.values,
    "k",
    lw=2.6,
    label="GLO12 (observed)",
)
ax.axhline(1.5, color="gray", ls="--", lw=0.8)
ax.axhline(0, color="gray", lw=0.6)
ax.text(
    pd.Timestamp("2025-10-20"), 1.56, "strong El Niño (1.5 K)", fontsize=8, color="gray"
)
ax.set_ylabel("Niño 3.4 anomaly (K, 1991–2020 base)")
ax.set_title(
    "SamudrACE 1° (GLO12 fine-tune): Niño 3.4 forecasts by 2026 start, ensemble mean and range",
    fontsize=10,
)
ax.legend(fontsize=7.5, ncol=2, title="start (members)", title_fontsize=8)
ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig(W / "fc2026/nino34_2026_by_start.png", dpi=140)
res["observed_glo12"] = {str(p): round(float(v), 2) for p, v in obs["2025-10":].items()}
json.dump(res, open(W / "fc2026/nino34_2026_by_start.json", "w"), indent=1)
print("saved")
