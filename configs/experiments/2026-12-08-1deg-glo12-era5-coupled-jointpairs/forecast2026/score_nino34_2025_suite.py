# ruff: noqa
# mypy: ignore-errors
"""2025 Nino3.4 hindcast scores of the 1deg GLO12 fine-tune (6 monthly starts x 8 members, 6 months; + calibration 2023-24), CPC 1991-2020 base via GLO12 clim + CPC offset. Lead 1 = first full calendar month after the start."""

import glob, json, pathlib, sys
import numpy as np, pandas as pd, xarray as xr

sys.path.insert(0, "/home/troya/glo12-1deg/fc2026")
W = pathlib.Path("/home/troya/glo12-1deg")
cpc = pd.read_csv(
    "/home/troya/operational-ic/seas5/cpc_ersst5_nino34_91-20.txt", sep=r"\s+"
)
cpc.columns = ["YR", "MON", "n12", "a12", "n3", "a3", "n4", "a4", "n34", "a34"]


def box(da):
    d = da.sel(lat=slice(-5, 5), lon=slice(190, 240))
    return d.weighted(np.cos(np.deg2rad(d.lat))).mean(("lat", "lon"))


g = (
    box(
        xr.open_zarr(
            W / "2026-12-08-glo12-ocean-1deg-19level-5day-2022-2025-cm4vars.zarr",
            chunks=None,
        ).sst
    )
    .load()
    .to_series()
)
g.index = pd.DatetimeIndex(g.index)
gm = g.groupby(g.index.to_period("M")).mean()
base = gm["2022-06":"2024-12"]
clim = base.groupby(base.index.month).mean()
sel = cpc[((cpc.YR > 2022) | ((cpc.YR == 2022) & (cpc.MON >= 6))) & (cpc.YR <= 2024)]
off = sel.groupby("MON").a34.mean()
obs = pd.Series(
    [v - clim[p.month] + off[p.month] for p, v in gm.items()], index=gm.index
)


def collect(pattern):
    rows = []
    for d in sorted(glob.glob(str(W / "suite" / pattern))):
        p = xr.open_dataset(d + "/ocean/monthly_mean_predictions.nc")
        b = box(p.sst).values
        vt = p.valid_time.values
        init = p.init_time.values
        cnt = p.counts.values
        for s in np.unique(init):
            i = np.where(init == s)[0]
            per = pd.DatetimeIndex(vt[i[0]]).to_period("M")
            ok = cnt[i[0]] >= 6
            st = pd.Timestamp(s)
            first = (
                (st + pd.Timedelta(days=3)).to_period("M")
                if st.day > 25
                else st.to_period("M")
            )
            a = np.array(
                [
                    [
                        b[m, k] - clim[per[k].month] + off[per[k].month]
                        for k in range(len(per))
                    ]
                    for m in i
                ]
            )
            for k, pp in enumerate(per):
                lead = (pp - first).n + 1
                if ok[k] and 1 <= lead <= 12 and pp in obs.index:
                    prev = first - 1
                    rows.append(
                        {
                            "start": str(st.date()),
                            "lead": lead,
                            "month": str(pp),
                            "ens": float(a[:, k].mean()),
                            "mem_sd": float(a[:, k].std(ddof=1)),
                            "obs": float(obs[pp]),
                            "pers": float(obs[prev]) if prev in obs.index else np.nan,
                            "mem_rmse": float(
                                np.sqrt(((a[:, k] - obs[pp]) ** 2).mean())
                            ),
                        }
                    )
    return pd.DataFrame(rows)


out = {}
for label, pat in (
    ("2025 holdout, 6 starts x 8", "hindcast-2025-6mo-ens8-m*"),
    ("2023-24 in-sample, 18 starts x 4", "hindcast-calib-2023-2024-g*"),
    ("Jan 2025 12-month x 8", "hindcast-2025-jan-12mo-ens8"),
):
    df = collect(pat)
    if df.empty:
        print(label, "no data")
        continue
    L = sorted(df.lead.unique())
    L = [l for l in L if (df.lead == l).sum() == df.start.nunique()] or L
    r = lambda col: [
        round(
            float(
                np.sqrt(((df[df.lead == l][col] - df[df.lead == l].obs) ** 2).mean())
            ),
            2,
        )
        for l in L
    ]
    bias = [
        round(float((df[df.lead == l].ens - df[df.lead == l].obs).mean()), 2) for l in L
    ]
    spread = [
        round(float(np.sqrt((df[df.lead == l].mem_sd ** 2).mean())), 2) for l in L
    ]
    d6 = df[df.lead.isin(L)]
    out[label] = {
        "leads": [int(l) for l in L],
        "rmse_ens_mean": r("ens"),
        "rmse_persistence": r("pers"),
        "bias": bias,
        "spread": spread,
        "pooled_acc": round(float(np.corrcoef(d6.ens, d6.obs)[0, 1]), 2),
        "pooled_acc_persistence": round(
            float(np.corrcoef(d6.pers.fillna(0), d6.obs)[0, 1]), 2
        ),
        "n_starts": int(df.start.nunique()),
    }
    print(
        label,
        "| leads",
        L,
        "\n   ens-mean RMSE",
        r("ens"),
        "\n   persistence  ",
        r("pers"),
        "\n   bias         ",
        bias,
        "\n   spread       ",
        spread,
        "\n   pooled ACC ours %.2f, persistence %.2f"
        % (out[label]["pooled_acc"], out[label]["pooled_acc_persistence"]),
    )
    df.to_csv(W / "suite" / ("nino34_" + pat.replace("*", "all") + ".csv"), index=False)
json.dump(out, open(W / "suite/nino34_scores.json", "w"), indent=1)
