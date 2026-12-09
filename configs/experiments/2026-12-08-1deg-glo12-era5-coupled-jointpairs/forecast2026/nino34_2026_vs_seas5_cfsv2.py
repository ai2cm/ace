"""Nino3.4 plumes for the twelve 2026 starts: SamudrACE 1deg (GLO12 fine-tune) vs SEAS5 and CFSv2, one panel per start.

Every system is bias corrected with its own climatology by (start month, lead), then moved to the CPC 1991-2020 base by
adding the CPC ERSSTv5 mean anomaly of that climatology's years, by calendar month:
  ours   box SST - GLO12 2022-06..2024-12 calendar-month climatology (the fine-tune's target; no lead dependence)
  SEAS5  51 members - 1993-2016 hindcast mean (25 members) at the same start month and lead
  CFSv2  operational, 4 cycles of the last 3 init days of the previous month - 1999-2010 reforecast mean, same construction
Observed = GLO12 box SST treated like ours.     python nino34_2026_vs_seas5_cfsv2.py     (env fme)
"""

# ruff: noqa
# mypy: ignore-errors
import glob, json, pathlib
import numpy as np, pandas as pd, xarray as xr
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

W = pathlib.Path("/home/troya/glo12-1deg")
D = pathlib.Path("/home/troya/operational-ic")
S5 = D / "seas5"
CF = D / "cfsv2"
cpc = pd.read_csv(S5 / "cpc_ersst5_nino34_91-20.txt", sep=r"\s+")
cpc.columns = ["YR", "MON", "n12", "a12", "n3", "a3", "n4", "a4", "n34", "a34"]


def cpc_off(y0, m0, y1, m1):
    s = cpc[
        ((cpc.YR > y0) | ((cpc.YR == y0) & (cpc.MON >= m0)))
        & ((cpc.YR < y1) | ((cpc.YR == y1) & (cpc.MON <= m1)))
    ]
    return np.array([float(s[s.MON == m].a34.mean()) for m in range(1, 13)])


clim_cpc = cpc[(cpc.YR >= 1991) & (cpc.YR <= 2020)].groupby("MON").n34.mean()  # deg C
off_g, off_s5, off_cf = (
    cpc_off(2022, 6, 2024, 12),
    cpc_off(1993, 1, 2016, 12),
    cpc_off(1999, 1, 2010, 12),
)


def box(da):
    d = da.sel(lat=slice(-5, 5), lon=slice(190, 240))
    return d.weighted(np.cos(np.deg2rad(d.lat))).mean(("lat", "lon"))


def ym_add(y, m, k):
    mm = m + k
    return y + (mm - 1) // 12, (mm - 1) % 12 + 1


# observed (GLO12) and ours
g = (
    xr.concat(
        [
            box(xr.open_zarr(p, chunks=None).sst)
            for p in (
                W / "2026-12-08-glo12-ocean-1deg-19level-5day-2022-2025-cm4vars.zarr",
                W / "fc2026/glo12-2026-cm4vars.zarr",
            )
        ],
        "time",
    )
    .load()
    .to_series()
)
g.index = pd.DatetimeIndex(g.index)
n = g.groupby(g.index.to_period("M")).count()
gm = g.groupby(g.index.to_period("M")).mean()[n >= 5]
clim_g = gm["2022-06":"2024-12"]
clim_g = clim_g.groupby(clim_g.index.month).mean()
obs = pd.Series(
    [v - clim_g[p.month] + off_g[p.month - 1] for p, v in gm.items()], index=gm.index
)


def ours(d):
    ds = xr.open_dataset(pathlib.Path(d) / "ocean/monthly_mean_predictions.nc")
    b = box(ds.sst).values
    vt = pd.DatetimeIndex(ds.valid_time.values[0])
    keep = ds.counts.values[0] >= 5
    a = b - np.array([clim_g[m] for m in vt.month])[None] + off_g[vt.month - 1][None]
    return vt[keep].to_period("M"), a[:, keep]


# SEAS5
s5box = (
    lambda ds: ds["sst"]
    .weighted(np.cos(np.deg2rad(ds.latitude)))
    .mean(("latitude", "longitude"))
)
s5_fc = xr.concat(
    [
        s5box(xr.open_dataset(S5 / f))
        for f in (
            "seas5_sst_2026_jan-sep.nc",
            "seas5_sst_2026-10.nc",
            "seas5_sst_2026-11.nc",
            "seas5_sst_2026-12.nc",
        )
        if (S5 / f).exists()
    ],
    "forecast_reference_time",
)
s5_hc = xr.concat(
    [
        s5box(xr.open_dataset(f))
        for f in sorted(glob.glob(str(S5 / "hindcast/seas5_sst_*.nc")))
    ],
    "forecast_reference_time",
)


def seas5(m):
    if np.datetime64(f"2026-{m:02d}-01") not in s5_fc.forecast_reference_time.values:
        return None
    fc = s5_fc.sel(forecast_reference_time=f"2026-{m:02d}-01").transpose(
        "number", "forecastMonth"
    )
    hc = s5_hc.sel(forecast_reference_time=s5_hc.forecast_reference_time.dt.month == m)
    assert hc.sizes["forecast_reference_time"] == 24, hc.sizes
    clim = (
        hc.mean(("number", "forecast_reference_time"))
        .sel(forecastMonth=fc.forecastMonth)
        .values
    )
    tm = [ym_add(2026, m, int(k) - 1) for k in fc.forecastMonth.values]
    return (
        pd.PeriodIndex([f"{y}-{mm:02d}" for y, mm in tm], freq="M"),
        fc.values - clim[None] + off_s5[[mm - 1 for _, mm in tm]][None],
        clim,
    )


# CFSv2
NLC = 9


def cfs_tab(f):
    return pd.read_csv(
        f, header=None, names=["initym", "initday", "cyc", "verif", "sst"]
    )


ref_tabs = [cfs_tab(CF / "cfsv2_extra.csv"), cfs_tab(CF / "cfsv2_nino34.csv")]
op = cfs_tab(CF / "cfsv2_operational_2026.csv")
op = pd.concat(
    [op[op.initym != 202602], cfs_tab(CF / "cfsv2_operational_2026_aws.csv")]
)  # NCEI lacks 2025-12, 2026-01 and part of 2026-02: AWS noaa-cfs-pds


def cfs_members(c, y, m):
    py, pm = ym_add(y, m, -1)
    sub = c[c.initym == py * 100 + pm]
    if len(sub) == 0:
        return None
    days = sorted(sub.initday.unique())[-3:]
    rows = []
    for d in days:
        for cyc in sorted(sub[sub.initday == d].cyc.unique()):
            s = sub[(sub.initday == d) & (sub.cyc == cyc)].groupby("verif").sst.mean()
            rows.append(
                [
                    s.get(ym_add(y, m, k)[0] * 100 + ym_add(y, m, k)[1], np.nan)
                    for k in range(NLC)
                ]
            )
    return np.array(rows), days


def cfsv2(m):
    ref = [
        r[0]
        for t in ref_tabs
        for yr in range(1999, 2011)
        if (r := cfs_members(t, yr, m)) is not None
    ]
    clim = np.nanmean([np.nanmean(r, 0) for r in ref], 0)
    r = cfs_members(op, 2026, m)
    if r is None:
        return None
    tm = [ym_add(2026, m, k) for k in range(NLC)]
    return (
        pd.PeriodIndex([f"{y}-{mm:02d}" for y, mm in tm], freq="M"),
        r[0] - clim[None] + off_cf[[mm - 1 for _, mm in tm]][None],
        len(ref),
        r[1],
        clim,
    )


C = {"ours": "#7b2d8b", "seas5": "#d35400", "cfsv2": "#1f77b4"}
dirs = sorted(glob.glob(str(W / "fc2026/results/2026-*")))
assert len(dirs) == 12
fig, axes = plt.subplots(3, 4, figsize=(17, 10.5), sharex=True, sharey=True)
res = {}
x = lambda per: per.to_timestamp() + pd.Timedelta(days=14)
OND = pd.period_range("2026-10", "2026-12", freq="M")
print(
    "start        nominal | OND-2026 mean: ours  SEAS5  CFSv2 | bias removed at lead 1/3/6 (K, vs CPC-base clim): SEAS5 | CFSv2"
)
for k, (ax, d) in enumerate(zip(axes.flat, dirs)):
    start = pathlib.Path(d).name
    m = k + 1  # k-th start pairs with the SEAS5/CFSv2 start of the 1st of month k+1
    assert abs((pd.Timestamp(start) - pd.Timestamp(2026, m, 1)).days) <= 3, (start, m)
    po, ao = ours(d)
    s = seas5(m)
    c = cfsv2(m)
    ax.fill_between(x(po), ao.min(0), ao.max(0), color=C["ours"], alpha=0.15, lw=0)
    ax.plot(
        x(po), ao.mean(0), color=C["ours"], lw=2.2, label="SamudrACE 1° (mean, range)"
    )
    r = {
        "nominal_start": f"2026-{m:02d}-01",
        "ours_members": int(ao.shape[0]),
        "ours": dict(zip(map(str, po), ao.mean(0).round(2).tolist())),
    }
    if s is not None:
        ps, as_, cl_s = s
        ax.fill_between(
            x(ps),
            np.percentile(as_, 10, 0),
            np.percentile(as_, 90, 0),
            color=C["seas5"],
            alpha=0.18,
            lw=0,
        )
        ax.plot(
            x(ps),
            as_.mean(0),
            color=C["seas5"],
            lw=2.2,
            label="SEAS5 (51 members: mean, 10–90%)",
        )
        r |= {
            "seas5": dict(zip(map(str, ps), as_.mean(0).round(2).tolist())),
            "seas5_bias_removed_by_lead": (
                cl_s - 273.15 - np.array([clim_cpc[q.month] for q in ps])
            )
            .round(2)
            .tolist(),
        }
    else:
        ax.text(
            0.97,
            0.05,
            "SEAS5 request queued at CDS",
            transform=ax.transAxes,
            ha="right",
            fontsize=8,
            color=C["seas5"],
        )
    if c is not None:
        pc, ac, nref, days, cl_c = c
        ok = np.isfinite(ac).any(0)
        pc, ac = pc[ok], ac[:, ok]
        ax.plot(
            x(pc),
            np.nanmean(ac, 0),
            color=C["cfsv2"],
            lw=2.2,
            label="CFSv2 (12-run lagged mean)",
        )
        r |= {
            "cfsv2": dict(zip(map(str, pc), np.nanmean(ac, 0).round(2).tolist())),
            "cfsv2_bias_removed_by_lead": (
                cl_c[ok] - 273.15 - np.array([clim_cpc[q.month] for q in pc])
            )
            .round(2)
            .tolist(),
            "cfsv2_init_days": [int(v) for v in days],
            "cfsv2_reforecast_years": nref,
        }
    o = obs["2025-12":]
    ax.plot(x(o.index), o.values, "k", lw=2.2, label="GLO12 (observed)")
    ax.axvline(pd.Timestamp(2026, m, 1), color="0.5", lw=0.8, ls=":")
    ax.axhline(1.5, color="gray", ls="--", lw=0.7)
    ax.axhline(0, color="gray", lw=0.5)
    ax.set_title(
        f"start {start}  (SEAS5 / CFSv2: 1 {pd.Timestamp(2026, m, 1):%b})", fontsize=9.5
    )
    ax.grid(alpha=0.25)
    ax.set_xlim(pd.Timestamp("2025-12-15"), pd.Timestamp("2027-09-15"))
    ax.tick_params(axis="x", rotation=45, labelsize=8)

    def ond(p, a):
        i = [j for j, q in enumerate(p) if q in OND]
        return float(np.nanmean(a[:, i])) if len(i) == 3 else np.nan

    r["OND2026"] = {
        "ours": round(ond(po, ao), 2),
        "seas5": round(ond(ps, as_), 2) if s is not None else float("nan"),
        "cfsv2": round(ond(pc, ac), 2) if c is not None else float("nan"),
    }
    pk = lambda p, a: f"{np.nanmax(np.nanmean(a, 0)):+.2f}"
    res[start] = r
    print(
        f"{start}  1 {pd.Timestamp(2026, m, 1):%b} | OND {r['OND2026']['ours']:+.2f} {r['OND2026']['seas5']:+.2f} {r['OND2026']['cfsv2']:+.2f} | peak {pk(po, ao)} {pk(ps, as_) if s is not None else '  -  '} {pk(pc, ac)} | bias removed SEAS5 {r.get('seas5_bias_removed_by_lead')} CFSv2 {r.get('cfsv2_bias_removed_by_lead')} | cfs days {days} nref {nref}"
    )
for ax in axes[:, 0]:
    ax.set_ylabel("Niño 3.4 anomaly (K, 1991–2020)")
axes[0, 0].legend(fontsize=7.5, loc="upper left")
fig.suptitle(
    "Niño 3.4 forecasts by 2026 start: SamudrACE 1° (GLO12 fine-tune) vs SEAS5 and CFSv2, each bias corrected with its own climatology",
    fontsize=12,
)
fig.tight_layout()
fig.savefig(W / "fc2026/nino34_2026_vs_seas5_cfsv2.png", dpi=130)
res["observed_glo12"] = {str(p): round(float(v), 2) for p, v in obs["2025-12":].items()}
json.dump(res, open(W / "fc2026/nino34_2026_vs_seas5_cfsv2.json", "w"), indent=1)
print("saved")
