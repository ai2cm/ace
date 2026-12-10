# ruff: noqa
# mypy: ignore-errors
"""Atmosphere on observed (GLO12) SST vs the coupled control vs ERA5: equatorial wind response, 2026 starts."""

import json, pathlib, sys
import numpy as np, pandas as pd, xarray as xr
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

W = pathlib.Path("/home/troya/glo12-1deg")
FC = W / "fc2026"


def bx(da, lo0, lo1, la="lat", lo="lon"):
    d = da.sel({lo: slice(lo0, lo1)})
    d = d.where(abs(d[la]) <= 5, drop=True)
    return d.weighted(np.cos(np.deg2rad(d[la]))).mean((la, lo))


REG = {
    "Niño 4 (160E-150W)": (160, 210),
    "West-central (130E-180)": (130, 180),
    "Niño 3.4 (170-120W)": (190, 240),
}
# ERA5: U10 (ARCO monthly, 2022-06..2024-12 + 2026) and stress (training-convention; clim from the free run's target file, 2026 from the 6-hourly build)
e = xr.open_dataset(FC / "diag/era5_u10_eq_monthly.nc")["10m_u_component_of_wind"]
eym = pd.PeriodIndex(e.ym.values, freq="M")
tg = xr.open_dataset(W / "suite/fullrecord/atmosphere/monthly_mean_target.nc").isel(
    sample=0
)
tt = pd.DatetimeIndex(tg.valid_time.values).to_period("M")
s6 = (
    xr.open_zarr(FC / "stress/era5_stress_6h_2026.zarr")
    .eastward_surface_wind_stress.sel(latitude=slice(-6, 6))
    .load()
)
s26 = (
    s6.assign_coords(
        ym=("time", pd.DatetimeIndex(s6.time.values).to_period("M").astype(str))
    )
    .groupby("ym")
    .mean()
)
sst_o = (
    xr.open_zarr(FC / "glo12-2026-cm4vars.zarr", chunks=None)
    .sst.sel(lat=slice(-6, 6))
    .load()
)
starts = sys.argv[1:] or ["2026-05-03", "2026-06-02", "2026-07-02"]
out = {}
fig, axes = plt.subplots(
    len(starts),
    2 * len(REG),
    figsize=(4.2 * 2 * len(REG), 3.2 * len(starts)),
    squeeze=False,
)
for r, start in enumerate(starts):
    out[start] = {}
    print(f"\n=== start {start}")
    runs = {
        "coupled (control)": FC / f"results/{start}",
        "ocean gets ERA5 stress": FC / f"results_stress/{start}",
        "atmosphere on observed SST": FC / f"results_obssst/{start}",
    }
    cols = {
        "coupled (control)": "#7b2d8b",
        "ocean gets ERA5 stress": "#1a9641",
        "atmosphere on observed SST": "#d95f02",
    }
    for c, (reg, (lo0, lo1)) in enumerate(REG.items()):
        su = pd.Series(bx(e, lo0, lo1, "latitude", "longitude").values, index=eym)
        b = su["2022-06":"2024-12"]
        cu = b.groupby(b.index.month).mean()
        st = pd.Series(
            bx(tg.eastward_surface_wind_stress, lo0, lo1).values * -1e3, index=tt
        )
        b = st["2022-06":"2024-12"]
        ct = b.groupby(b.index.month).mean()
        so = pd.Series(
            bx(s26, lo0, lo1, "latitude", "longitude").values * -1e3,
            index=pd.PeriodIndex(s26.ym.values, freq="M"),
        )["2026-05":"2026-11"]
        obs = {
            "U10 (m/s)": (su["2026-05":"2026-11"], cu),
            "eastward stress on the ocean (mPa)": (so, ct),
        }
        for j, (var, name, sc) in enumerate(
            (
                ("U10 (m/s)", "UGRD10m", 1),
                (
                    "eastward stress on the ocean (mPa)",
                    "eastward_surface_wind_stress",
                    -1e3,
                ),
            )
        ):
            ax = axes[r, 2 * c + j]
            o, cl = obs[var]
            oa = o - cl.reindex(o.index.month).values
            key = f"{reg} {var}"
            out[start][key] = {
                "ERA5": {str(p): round(float(v), 2) for p, v in oa.items()}
            }
            ax.plot(
                oa.index.to_timestamp() + pd.Timedelta(days=14),
                oa.values,
                "k",
                lw=2.2,
                label="ERA5",
            )
            for lab, d in runs.items():
                ds = xr.open_dataset(d / "atmosphere/monthly_mean_predictions.nc")
                if name not in ds:
                    continue
                vt = pd.DatetimeIndex(ds.valid_time.values[0])
                keep = (ds.counts.values[0] >= 100) & (vt <= pd.Timestamp("2026-11-30"))
                p = vt.to_period("M")[keep]
                f = (
                    bx(ds[name], lo0, lo1).values[:, keep] * sc
                    - cl.reindex(p.month).values[None]
                )
                x = p.to_timestamp() + pd.Timedelta(days=14)
                ax.fill_between(
                    x, f.min(0), f.max(0), color=cols[lab], alpha=0.15, lw=0
                )
                ax.plot(x, f.mean(0), color=cols[lab], lw=2, label=lab)
                out[start][key][lab] = dict(
                    zip(map(str, p), f.mean(0).round(2).tolist())
                )
            ax.axhline(0, color="0.6", lw=0.6)
            ax.grid(alpha=0.25)
            ax.tick_params(axis="x", rotation=45, labelsize=7)
            if r == 0:
                ax.set_title(f"{reg}\n{var} anomaly", fontsize=9)
            if c == 0 and j == 0:
                ax.set_ylabel(f"start {start}", fontsize=9)
            mo = list(out[start][key]["ERA5"])
            mo = [m for m in mo if m >= start[:7]]
            print(f"{key}\n   months    " + " ".join(f"{m[5:]:>6s}" for m in mo))
            for lab, v in out[start][key].items():
                print(
                    f"   {lab[:10]:10s}"
                    + " ".join(f"{v.get(m, float('nan')):+6.2f}" for m in mo)
                )
    # what SST the atmosphere saw: Nino3.4 surface_temperature of the obs-SST run vs GLO12 monthly
    ds = xr.open_dataset(
        runs["atmosphere on observed SST"] / "atmosphere/monthly_mean_predictions.nc"
    )
    vt = pd.DatetimeIndex(ds.valid_time.values[0]).to_period("M")
    a = bx(ds.surface_temperature, 190, 240).mean("sample").values
    g = bx(sst_o, 190, 240).to_series()
    g = g.groupby(pd.DatetimeIndex(g.index).to_period("M")).mean()
    print(
        "   check: Niño 3.4 surface temperature seen by the atmosphere minus GLO12 monthly SST (K): "
        + " ".join(f"{a[i] - g.get(p, np.nan):+.2f}" for i, p in enumerate(vt))
    )
axes[0, 0].legend(fontsize=7)
fig.suptitle(
    "Equatorial (5S-5N) zonal wind response in 2026: atmosphere given observed GLO12 SST vs coupled runs vs ERA5 (ensemble mean and range, anomalies from ERA5 2022-06..2024-12)",
    fontsize=11,
)
fig.tight_layout()
fig.savefig(FC / "diag/obssst_experiment.png", dpi=130)
json.dump(out, open(FC / "diag/obssst_experiment.json", "w"), indent=1)
print("saved")
