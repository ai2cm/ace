# ruff: noqa
# mypy: ignore-errors
"""GLO12 1deg store vs the UFS 1deg cm4vars store (the checkpoint's training data): variables, grid, masks, time stamps,
NaN-ness, and area-weighted mean / std over the overlap 2022-06..2023-10 (unit / convention check).
"""

import numpy as np
import xarray as xr

G = xr.open_zarr(
    "gs://vcm-ml-intermediate/2026-10-22-glo12-ocean-1deg-19level-5day-2022-2025.zarr",
    chunks=None,
)
U = xr.open_zarr(
    "gs://vcm-ml-intermediate/ufs-replay-ocean-1deg-19level-5day/2026-11-29-ufs-replay-ocean-1deg-19level-1980-2023-cm4vars.zarr",
    chunks=None,
)
print("grid equal:", np.allclose(G.lat, U.lat), np.allclose(G.lon, U.lon))
print(
    "UFS time",
    str(U.time.values[0])[:16],
    str(U.time.values[-1])[:16],
    "| GLO12",
    str(G.time.values[0])[:16],
    str(G.time.values[-1])[:16],
)
gv, uv = set(G.data_vars), set(U.data_vars)
print("in UFS not GLO12:", sorted(uv - gv))
print("in GLO12 not UFS:", sorted(gv - uv))
print("attrs GLO12:", {k: str(v)[:150] for k, v in G.attrs.items()})
w = np.cos(np.deg2rad(G.lat.values))[:, None] * np.ones((1, 360))
gs = G.sel(time=slice("2022-06-01", "2023-10-10"))
us = U.sel(time=slice("2022-06-01", "2023-10-11"))
print("overlap n:", gs.sizes["time"], us.sizes["time"])


def st(d, v):
    x = (
        d[v].values
        if "time" not in d[v].dims
        else d[v].isel(time=slice(None, None, 6)).values
    )
    ok = np.isfinite(x)
    if not ok.any():
        return (np.nan, np.nan, 0.0)
    ww = np.broadcast_to(w, x.shape) if x.ndim >= 2 else np.ones_like(x)
    m = (x[ok] * ww[ok]).sum() / ww[ok].sum()
    s = np.sqrt((((x[ok] - m) ** 2) * ww[ok]).sum() / ww[ok].sum())
    return (float(m), float(s), float(ok.mean()))


names = [
    "sst",
    "zos",
    "SSH",
    "thetao_0",
    "thetao_5",
    "thetao_10",
    "thetao_18",
    "so_0",
    "so_10",
    "so_18",
    "uo_0",
    "vo_0",
    "uo_10",
    "ocean_sea_ice_fraction",
    "sea_ice_volume",
    "HI",
    "UI",
    "VI",
    "sfdsi",
    "hfds_total_area",
    "tauuo",
    "tauvo",
    "wfo",
    "hfgeou",
    "deptho",
    "land_fraction",
    "sea_surface_fraction",
    "mask_2d",
    "mask_0",
    "mask_18",
    "idepth_0",
    "idepth_1",
    "idepth_19",
    "DLWRFsfc",
    "PRATEsfc",
    "eastward_surface_wind_stress",
]
print(
    f"{'var':30s} {'GLO12 mean':>11s} {'std':>9s} {'finite':>6s} | {'UFS mean':>11s} {'std':>9s} {'finite':>6s}"
)
for v in names:
    a = st(gs, v) if v in gv else None
    b = st(us, v) if v in uv else None
    f = lambda t: "%11.4g %9.4g %6.3f" % t if t else "%28s" % "absent"
    print(f"{v:30s} {f(a)} | {f(b)}")
for m in ["mask_2d", "mask_0", "mask_10", "mask_18"]:
    if m in gv and m in uv:
        a, b = G[m].values, U[m].values
        print(
            m,
            "cells GLO12 ocean",
            int((a == 1).sum()),
            "UFS ocean",
            int((b == 1).sum()),
            "GLO12-only",
            int(((a == 1) & (b != 1)).sum()),
            "UFS-only",
            int(((b == 1) & (a != 1)).sum()),
        )
a = np.isfinite(G.thetao_0.isel(time=0).values)
b = np.isfinite(U.thetao_0.isel(time=-1).values)
print(
    "thetao_0 finite: GLO12",
    int(a.sum()),
    "UFS",
    int(b.sum()),
    "GLO12-only",
    int((a & ~b).sum()),
    "UFS-only",
    int((b & ~a).sum()),
)
print(
    "land_fraction max abs diff",
    float(np.nanmax(np.abs(G.land_fraction.values - U.land_fraction.values))),
    "cells >0.1:",
    int((np.abs(G.land_fraction.values - U.land_fraction.values) > 0.1).sum()),
)
print(
    "deptho: GLO12 max",
    float(np.nanmax(G.deptho)),
    "UFS max",
    float(np.nanmax(U.deptho)),
)
