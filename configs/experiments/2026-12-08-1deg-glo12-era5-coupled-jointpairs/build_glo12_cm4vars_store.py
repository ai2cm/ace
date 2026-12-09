# ruff: noqa: E501, UP031
"""Derived GLO12 1deg training store for the UFS-trained 1deg SamudrACE ocean, plus its normalization stats.

Source: the GLO12 1deg 5-day store built on the UFS level grid (2026-12-08 build of scripts/glorys; the 2026-09/10 builds
are on stale levels, see TARGET_INTERFACES there). 261 states, each the GLO12 DAILY MEAN of day D, every 5th day.

Changes, so the checkpoint's variable set and conventions load unchanged (the cm4vars layout of the UFS store):
- time relabelled D 00Z -> D 18Z: the UFS stores label a time mean at its last 6-hourly sample (window end minus 6 h), and
  every coupled sample the checkpoint saw starts an ocean step at 18Z. 18Z is on the ERA5 6-hourly axis.
- zos has its sea-surface-fraction-weighted global mean removed at every time (the UFS zos is demeaned and the corrector
  holds the global mean at 0; GLO12's sits at about +0.05 m). SSH (absent in GLO12) is a copy of that zos.
- sfdsi, UI, VI: zeros over ocean, NaN on land, as in the UFS cm4vars store (GLO12's real ice velocities are NOT used:
  the UFS-trained ocean only ever saw zeros).
- hfds_total_area, tauuo, tauvo, wfo (all-NaN in GLO12): zeros over ocean so the 88 ocean outputs keep their channels;
  the fine-tune gives them loss weight 0.
- layer 18 (5596-6004 m): GLO12's deepest level (5501-5958 m) is all fill, so the remap leaves the layer empty. It is
  filled in the UFS mask_18 cells where GLO12 has layer 17, with GLO12 layer 17 plus the UFS time-mean difference
  (layer 18 - layer 17) of each cell, for thetao, so, uo, vo; mask_18 is set to those cells.
<src zarr> may be a comma-separated list of date shards (concatenated along time).
Stats: the GLO12 training period 2022-06..2024-12 with scripts/data_process/get_stats.py's formulas (centering = mean,
scaling-full-field = std, scaling-residual = std of the 5-day difference); entries for the placeholder channels are copied
from the UFS 1deg stats bundle so those channels keep the normalization the checkpoint was trained with.

    python build_glo12_cm4vars_store.py <src zarr> <out zarr> <ufs stats dir> <out stats dir>
"""

import sys

import numpy as np
import pandas as pd
import torch
import xarray as xr

from fme.core.coordinates import LatLonCoordinates

src, out, ufs_stats, out_stats = sys.argv[1:5]
ZERO = ["sfdsi", "UI", "VI", "hfds_total_area", "tauuo", "tauvo", "wfo"]
UFS = "gs://vcm-ml-intermediate/ufs-replay-ocean-1deg-19level-5day/2026-10-06-ufs-replay-ocean-1deg-19level-1994-2023.zarr"
parts = [xr.open_zarr(p, chunks=None) for p in src.split(",")]
if len(parts) > 1:
    tv0 = [v for v in parts[0].data_vars if "time" in parts[0][v].dims]
    g = xr.merge([xr.concat([p[tv0] for p in parts], "time"), parts[0].drop_vars(tv0)])
    assert g.time.to_index().is_monotonic_increasing and g.time.to_index().is_unique
else:
    g = parts[0]
ufs = xr.open_zarr(UFS, chunks=None)
deep = ufs["mask_18"].load().values == 1
DEEP = {}
for f in ("thetao", "so", "uo", "vo"):
    off = (
        (ufs[f"{f}_18"] - ufs[f"{f}_17"])
        .isel(time=slice(None, None, 6))
        .mean("time")
        .load()
        .values
    )
    DEEP[f"{f}_18"] = (f"{f}_17", np.where(deep, off, np.nan))
deep_cells = None
t18 = pd.DatetimeIndex(g.time.values) + pd.Timedelta(hours=18)
ocean2d = g["mask_2d"].load().values == 1
area = LatLonCoordinates(
    lat=torch.as_tensor(g.lat.values), lon=torch.as_tensor(g.lon.values)
).area_weights.numpy()
ssf = g["sea_surface_fraction"].load().values
w = np.where(ocean2d, area * ssf, 0.0)
w = w / w.sum()
tvars = [v for v in g.data_vars if "time" in g[v].dims]
svars = [v for v in g.data_vars if "time" not in g[v].dims]
first = True
for v in sorted(set(tvars) | set(ZERO) | {"SSH"}):
    if v in ZERO:
        a = np.where(ocean2d[None], 0.0, np.nan).astype("float32")
        a = np.broadcast_to(a, (len(t18), *ocean2d.shape)).copy()
        attrs = {
            "long_name": f"placeholder for {v}: zero over ocean (not available from GLO12)",
            "units": "",
        }
    elif v in ("zos", "SSH"):
        z = g["zos"].load().values
        gm = np.nansum(np.where(np.isfinite(z), z, 0.0) * w[None], axis=(1, 2))
        a = (z - gm[:, None, None]).astype("float32")
        attrs = dict(g["zos"].attrs) | {
            "note": "global (sea-surface-fraction weighted) mean removed at every time"
        }
        if v == "zos":
            print(
                "zos global mean removed: %.4f .. %.4f m" % (gm.min(), gm.max()),
                flush=True,
            )
    elif v in DEEP:
        base, off = DEEP[v]
        a = (g[base].load().values + off[None]).astype("float32")
        cells = np.isfinite(a).all(0)
        a = np.where(cells[None], a, np.nan)
        deep_cells = cells if deep_cells is None else deep_cells & cells
        attrs = dict(g[v].attrs) | {
            "note": f"GLO12 has no data in this layer: GLO12 {base} + UFS time-mean ({v} - {base})"
        }
        print(
            v,
            "filled cells",
            int(cells.sum()),
            "of UFS",
            int(deep.sum()),
            "mean %.4f" % np.nanmean(a),
            flush=True,
        )
    else:
        a = g[v].load().values.astype("float32")
        attrs = dict(g[v].attrs)
    ds = xr.Dataset(
        {v: (("time", "lat", "lon"), a, attrs)},
        coords={"time": t18, "lat": g.lat.values, "lon": g.lon.values},
    )
    ds[v].encoding = {"chunks": (1, 180, 360)}
    ds.to_zarr(out, mode="w" if first else "a", consolidated=False)
    first = False
st = g[svars].load()
assert deep_cells is not None
st["mask_18"] = st["mask_18"].copy(data=deep_cells.astype(st["mask_18"].dtype))
print("mask_18 cells", int(deep_cells.sum()), flush=True)
for v in svars:
    st[v].encoding = {}
st.attrs = {}
st.to_zarr(out, mode="a", consolidated=False)
import zarr  # noqa: E402

zarr.consolidate_metadata(out)
d = xr.open_zarr(out, chunks=None)
print(
    "wrote",
    out,
    dict(d.sizes),
    len(d.data_vars),
    "vars; time",
    d.time.values[0],
    d.time.values[-1],
    flush=True,
)

if (
    out_stats == "none"
):  # a store outside the training period (2026 forecast states): no stats
    sys.exit(0)
# ---- stats on the training years
tr = d.sel(time=slice("2022-06-01", "2024-12-31"))
dims = ["time", "lat", "lon"]
tv = [v for v in tr.data_vars if "time" in tr[v].dims]
sv = [v for v in tr.data_vars if "time" not in tr[v].dims and tr[v].dims]
sc = [v for v in tr.data_vars if not tr[v].dims]
cen, sff, sres = {}, {}, {}
for v in tv:
    x = tr[v].load()
    cen[v] = x.mean(dims)
    sff[v] = x.std(dims)
    sres[v] = x.diff("time").std(dims)
for v in sv:
    x = tr[v].load()
    cen[v] = x.mean()
    sff[v] = sres[v] = x.std()
import pathlib  # noqa: E402

pathlib.Path(out_stats).mkdir(parents=True, exist_ok=True)
for name, vals in (
    ("centering", cen),
    ("scaling-full-field", sff),
    ("scaling-residual", sres),
):
    ds = xr.Dataset({k: x.drop_vars([c for c in x.coords]) for k, x in vals.items()})
    ref = xr.open_dataset(f"{ufs_stats}/{name}.nc")
    for v in ZERO:
        ds[v] = ref[v]
    ds["SSH"] = ds["zos"]
    missing = [v for v in ref.data_vars if v not in ds]
    for v in missing:  # anything else the UFS bundle carries and GLO12 does not
        ds[v] = ref[v]
    bad = [
        v
        for v in ds.data_vars
        if not np.isfinite(ds[v].values).all()
        or (
            name != "centering"
            and float(ds[v]) == 0
            and v not in ZERO
            and not v.startswith(("mask", "idepth"))
        )
    ]
    ds.attrs["history"] = (
        f"GLO12 1deg stats 2022-06..2024-12 from {out}; {ZERO} and {missing} copied from the UFS 1deg stats bundle"
    )
    ds.to_netcdf(f"{out_stats}/{name}.nc")
    cmp = {
        v: (float(ref[v]), float(ds[v]))
        for v in (
            "thetao_0",
            "thetao_10",
            "so_0",
            "zos",
            "sea_ice_volume",
            "ocean_sea_ice_fraction",
            "uo_0",
        )
        if v in ref
    }
    print(
        name,
        "n",
        len(ds.data_vars),
        "| copied from UFS beyond placeholders:",
        missing,
        "| suspicious:",
        bad,
        flush=True,
    )
    print(
        "   UFS vs GLO12:",
        {k: (round(a, 4), round(b, 4)) for k, (a, b) in cmp.items()},
        flush=True,
    )
