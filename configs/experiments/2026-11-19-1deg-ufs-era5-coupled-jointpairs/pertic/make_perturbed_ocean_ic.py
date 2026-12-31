# ruff: noqa
"""Perturbed ocean initial conditions for the 2002-2011 seasonal hindcasts of the 24-hour model.

Adds, to the UFS-Replay daily ocean state of every hindcast start, the disagreement between the three ocean
reanalyses of the Copernicus Marine multi-reanalysis ensemble (C-GLORS, GLORYS2V4, ORAS5) on that day:
perturbation_k = (member_k anomaly) - (mean of the three anomalies), anomalies from each member's own calendar-month
mean over the start days (built on the VM by operational-ic/oras5_ens/build_pert.py and mounted at /pert).
Six members: +/- each of the three perturbations. Temperature, salinity, currents on the 19 layers and sea level
are perturbed; cells with sea ice at the start, cells where the reanalyses have no data and the sea-ice state are
left unchanged. Writes /results/ic_p<n>.nc (n = 1..6), each with every variable of the store at the 120 start times.

    python make_perturbed_ocean_ic.py
"""

import numpy as np
import xarray as xr

STORE = "/climate-default/2026-12-23-ufs-replay-ocean-1deg-19level-daily-1994-2023-cm4vars.zarr"
V3 = ("thetao", "so", "uo", "vo")
pert = xr.open_dataset("/pert/perturbations.nc")
ds = xr.open_zarr(STORE).sel(time=pert.time.values).load()
assert ds.sizes["time"] == pert.sizes["time"] == 120, (dict(ds.sizes), dict(pert.sizes))
lat = [c for c in ds.coords if c.startswith("lat")][0]
lon = [c for c in ds.coords if c.startswith("lon")][0]
assert (
    ds[lat].values[0] < ds[lat].values[-1]
    and abs(float(ds[lon].values[0]) - 0.5) < 1e-3
), (ds[lat].values[:2], ds[lon].values[:2])
assert np.abs(ds[lat].values - pert.lat.values).max() < 0.8 and np.allclose(
    ds[lon].values, pert.lon.values
)
ice = np.nan_to_num(ds["ocean_sea_ice_fraction"].values, nan=1.0) > 0
LAT, LON = np.meshgrid(ds[lat].values, ds[lon].values, indexing="ij")
box = (np.abs(LAT) <= 5) & (LON >= 190) & (LON <= 240)
MEMBERS = [(0, 1), (1, 1), (2, 1), (0, -1), (1, -1), (2, -1)]
# largest perturbation allowed in a cell (a few coastal and ice-edge cells of the reanalyses differ by far more)
CLIP = {"thetao": 3.0, "so": 1.0, "uo": 0.5, "vo": 0.5, "zos": 0.3}
W = np.cos(np.deg2rad(LAT))
for n, (m, sign) in enumerate(MEMBERS, 1):
    out = ds.copy(deep=True)
    for v in V3:
        for k in range(19):
            p = sign * pert[v].isel(member=m, layer=k).values
            p = np.clip(
                np.where(np.isfinite(p) & ~ice, p, 0.0), -CLIP[v], CLIP[v]
            ).astype("float32")
            new = out[f"{v}_{k}"].values + p
            if v == "so":
                new = np.where(np.isfinite(new), np.maximum(new, 0.0), new)
            out[f"{v}_{k}"] = (out[f"{v}_{k}"].dims, new.astype(out[f"{v}_{k}"].dtype))
            if v == "thetao" and k in (0, 7):
                print(
                    f"member {n} thetao_{k}: rms perturbation Nino3.4 {np.sqrt((p[:, box] ** 2).mean()):.3f} K, "
                    f"global {np.sqrt((p ** 2)[np.isfinite(ds[f'thetao_{k}'].values)].mean()):.3f} K",
                    flush=True,
                )
    p = sign * pert["zos"].isel(member=m).values
    # the reanalyses differ in their global-mean sea level and its trend; the model's sea level has no global mean
    ok = np.isfinite(p)
    p = p - (np.where(ok, p, 0.0) * W).sum((1, 2), keepdims=True) / (ok * W).sum(
        (1, 2), keepdims=True
    )
    p = np.clip(np.where(ok & ~ice, p, 0.0), -CLIP["zos"], CLIP["zos"]).astype(
        "float32"
    )
    print(
        f"member {n} zos: rms perturbation Nino3.4 {np.sqrt((p[:, box] ** 2).mean()):.3f} m",
        flush=True,
    )
    out["zos"] = (out["zos"].dims, (out["zos"].values + p).astype(out["zos"].dtype))
    if "sst" in out:
        d = out["thetao_0"].values - ds["thetao_0"].values
        out["sst"] = (
            out["sst"].dims,
            (ds["sst"].values + np.nan_to_num(d)).astype(out["sst"].dtype),
        )
    out.attrs["perturbation"] = (
        f"{'+' if sign > 0 else '-'} member {str(pert.member.values[m])} minus ensemble mean anomaly, Copernicus Marine GLOBAL_MULTIYEAR_PHY_ENS_001_031"
    )
    out.to_netcdf(f"/results/ic_p{n}.nc")
    print("wrote", f"/results/ic_p{n}.nc", dict(out.sizes), flush=True)
