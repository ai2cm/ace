# ruff: noqa
# mypy: ignore-errors
"""Pacific Northwest seasonal outlook from the 2026 1deg SamudrACE-GLO12 forecasts (starts near 1 Sep / Oct / Nov / Dec).

Anomalies vs ERA5 1991-2020 (same 1deg store the atmosphere was trained on). Model bias by calendar month is estimated from
the free-running full-record rollout 2022-06..2025-12 (prediction minus ERA5 target; 3-4 samples per month, rough) and
removed: additive for T2m, as a ratio for precipitation. Frozen precipitation is shown raw (no bias estimate available).
PNW = land cells in 42-49N, 124.5-116.5W.     python pnw_seasonal.py [start ...]       (env fme)
"""

import json, pathlib, sys
import numpy as np, pandas as pd, xarray as xr
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

W = pathlib.Path("/home/troya/glo12-1deg")
R = W / "fc2026/results"
OUT = W / "fc2026/pnw"
starts = sys.argv[1:] or ["2026-08-31", "2026-09-30", "2026-10-30", "2026-11-29"]
LABEL = {
    "2026-08-31": "1 Sep (Aug 31)",
    "2026-09-30": "1 Oct (Sep 30)",
    "2026-10-30": "1 Nov (Oct 30)",
    "2026-11-29": "1 Dec (Nov 29)",
}
era = xr.open_dataset(OUT / "era5_1deg_monthly_1991-2020.nc")
lat, lon = era.lat.values, era.lon.values
lf = xr.open_zarr(
    W / "fc2026/bundle/atmos_forcing.zarr", chunks=None
).land_fraction.values
mon = era.time.dt.month
clim = era.groupby(mon).mean("time")
sd = era.groupby(mon).std("time")
fp = xr.open_dataset(
    W / "suite/fullrecord/atmosphere/monthly_mean_predictions.nc"
).isel(sample=0)
ft = xr.open_dataset(W / "suite/fullrecord/atmosphere/monthly_mean_target.nc").isel(
    sample=0
)
fm = pd.DatetimeIndex(fp.valid_time.values).month
bias_t = np.stack(
    [
        (fp.TMP2m.values[fm == m] - ft.TMP2m.values[fm == m]).mean(0)
        for m in range(1, 13)
    ]
)
ratio_p = np.stack(
    [
        fp.PRATEsfc.values[fm == m].mean(0)
        / np.maximum(ft.PRATEsfc.values[fm == m].mean(0), 1e-9)
        for m in range(1, 13)
    ]
)
ratio_p = np.clip(ratio_p, 0.5, 2.0)
pnw = (
    (lat[:, None] >= 42)
    & (lat[:, None] <= 49)
    & (lon[None] >= 235.5)
    & (lon[None] <= 243.5)
    & (lf > 0.5)
)
wgt = np.where(pnw, np.cos(np.deg2rad(lat))[:, None], 0.0)
wgt /= wgt.sum()
print(
    "PNW cells",
    int(pnw.sum()),
    "| model bias in PNW (full-record run): T2m DJF %+.2f K, precip DJF x%.2f"
    % (
        (bias_t[[11, 0, 1]].mean(0) * wgt).sum(),
        (ratio_p[[11, 0, 1]].mean(0) * wgt).sum(),
    ),
)
SEASONS = {
    "OND 2026": ["2026-10", "2026-11", "2026-12"],
    "DJF 2026-27": ["2026-12", "2027-01", "2027-02"],
    "JFM 2027": ["2027-01", "2027-02", "2027-03"],
    "MAM 2027": ["2027-03", "2027-04", "2027-05"],
}
res = {}
maps = {}
for s in starts:
    f = R / s / "atmosphere/monthly_mean_predictions.nc"
    if not f.exists():
        print(s, "missing")
        continue
    ds = xr.open_dataset(f)
    per = pd.DatetimeIndex(ds.valid_time.values[0]).to_period("M")
    cnt = ds.counts.values[0]
    ok = cnt >= 100
    T = ds.TMP2m.values
    P = ds.PRATEsfc.values * 86400
    S = ds.total_frozen_precipitation_rate.values * 86400
    mi = np.array([p.month - 1 for p in per])
    Ta = (
        T - bias_t[mi][None] - clim.TMP2m.values[mi][None]
    )  # (member, month, lat, lon) anomaly K
    Pc = P / ratio_p[mi][None]
    Pcl = clim.PRATEsfc.values[mi] * 86400
    Scl = clim.total_frozen_precipitation_rate.values[mi] * 86400
    res[s] = {"members": int(T.shape[0]), "monthly": {}, "seasonal": {}}
    for i, p in enumerate(per):
        if not ok[i] or p < pd.Period(s[:7], "M") + 1:
            continue
        t = (Ta[:, i] * wgt).sum((1, 2))
        pr = (Pc[:, i] * wgt).sum((1, 2)) / (Pcl[i] * wgt).sum() * 100
        sn = (S[:, i] * wgt).sum((1, 2)) / max((Scl[i] * wgt).sum(), 1e-9) * 100
        res[s]["monthly"][str(p)] = {
            "t2m_anom_K": round(float(t.mean()), 2),
            "t2m_frac_warm": round(float((t > 0).mean()), 2),
            "precip_pct": round(float(pr.mean())),
            "precip_frac_wet": round(float((pr > 100).mean()), 2),
            "snow_pct_raw": round(float(sn.mean())),
        }
    for name, months in SEASONS.items():
        idx = [i for i, p in enumerate(per) if str(p) in months and ok[i]]
        if len(idx) != 3 or pd.Period(months[0], "M") <= pd.Period(s[:7], "M"):
            continue
        ta = Ta[:, idx].mean(1)
        pc = Pc[:, idx].mean(1)
        pcl = Pcl[idx].mean(0)
        sn = S[:, idx].mean(1)
        scl = Scl[idx].mean(0)
        t = (ta * wgt).sum((1, 2))
        pr = (pc * wgt).sum((1, 2)) / (pcl * wgt).sum() * 100
        snw = (sn * wgt).sum((1, 2)) / max((scl * wgt).sum(), 1e-9) * 100
        m0 = [pd.Period(m, "M").month for m in months]
        ey = era.sel(time=era.time.dt.month.isin(m0))
        yr = ey.time.dt.year + (ey.time.dt.month >= 10) * (
            1 if m0[0] >= 10 and m0[-1] <= 3 and m0[0] > m0[-1] else 0
        )
        es = ey.groupby(yr.rename("yr")).mean("time")
        es = es.isel(yr=slice(1, -1)) if m0[0] > m0[-1] else es
        et = (es.TMP2m.values * wgt).sum((1, 2))
        ep = (es.PRATEsfc.values * wgt).sum((1, 2))
        ep = ep / ep.mean() * 100
        res[s]["seasonal"][name] = {
            "t2m_anom_K": round(float(t.mean()), 2),
            "t2m_member_sd": round(float(t.std(ddof=1)), 2),
            "t2m_frac_warm": round(float((t > 0).mean()), 2),
            "t2m_era5_interannual_sd": round(float(et.std(ddof=1)), 2),
            "precip_pct": round(float(pr.mean())),
            "precip_member_sd": round(float(pr.std(ddof=1))),
            "precip_frac_wet": round(float((pr > 100).mean()), 2),
            "precip_era5_interannual_sd_pct": round(float(ep.std(ddof=1))),
            "snow_pct_raw": round(float(snw.mean())),
        }
        if name == "DJF 2026-27":
            maps[s] = (
                ta.mean(0),
                pc.mean(0) / np.maximum(pcl, 1e-6) * 100,
                (ta > 0).mean(0),
                (pc > pcl[None]).mean(0),
            )
        v = res[s]["seasonal"][name]
        print(
            f"{s} {name:12s} n={T.shape[0]:2d} | T2m {v['t2m_anom_K']:+.2f} K (member sd {v['t2m_member_sd']}, {int(v['t2m_frac_warm']*100)}% warm; ERA5 yr-to-yr sd {v['t2m_era5_interannual_sd']}) | precip {v['precip_pct']}% (sd {v['precip_member_sd']}, {int(v['precip_frac_wet']*100)}% wet; ERA5 sd {v['precip_era5_interannual_sd_pct']}%) | snow raw {v['snow_pct_raw']}%"
        )
json.dump(res, open(OUT / "pnw_seasonal_2026-27.json", "w"), indent=1)
if maps:
    n = len(maps)
    fig, axes = plt.subplots(2, n, figsize=(3.6 * n, 6.4), squeeze=False)
    j0, j1 = np.searchsorted(lat, 30), np.searchsorted(lat, 62)
    i0, i1 = np.searchsorted(lon, 215), np.searchsorted(lon, 262)
    ext = [
        lon[i0] - 360 - 0.5,
        lon[i1 - 1] - 360 + 0.5,
        lat[j0] - 0.5,
        lat[j1 - 1] + 0.5,
    ]
    for k, (s, (ta, pp, fw, fwet)) in enumerate(maps.items()):
        for r, (fld, cmap, vmin, vmax, lab) in enumerate(
            (
                (ta, "RdBu_r", -3, 3, "T2m anomaly (K)"),
                (pp, "BrBG", 50, 150, "precip (% of normal)"),
            )
        ):
            a = axes[r, k]
            im = a.imshow(
                fld[j0:j1, i0:i1],
                origin="lower",
                extent=ext,
                cmap=cmap,
                vmin=vmin,
                vmax=vmax,
                aspect="auto",
            )
            a.contour(
                np.linspace(ext[0] + 0.5, ext[1] - 0.5, i1 - i0),
                np.linspace(ext[2] + 0.5, ext[3] - 0.5, j1 - j0),
                lf[j0:j1, i0:i1],
                levels=[0.5],
                colors="k",
                linewidths=0.7,
            )
            a.plot(
                [-124.5, -116.5, -116.5, -124.5, -124.5],
                [42, 42, 49, 49, 42],
                color="k",
                lw=1.0,
                ls="--",
            )
            a.set_title(f"start {LABEL.get(s, s)}" if r == 0 else "", fontsize=9)
            a.tick_params(labelsize=7)
            if k == n - 1:
                fig.colorbar(im, ax=axes[r, :].tolist(), shrink=0.85, label=lab)
    fig.suptitle(
        "SamudrACE 1° (GLO12 fine-tune): DJF 2026–27 outlook, ensemble mean vs ERA5 1991–2020 (model bias removed; PNW box dashed)",
        fontsize=10,
    )
    fig.savefig(OUT / "pnw_djf_2026-27_maps.png", dpi=140, bbox_inches="tight")
    print("saved maps")
