# ruff: noqa: E501, UP031
"""CM4-variable-set twin of the daily 1deg UFS store on weka, as build_cm4vars_store.py did for the 5-day store
(2026-11-02-1deg-ufs-ftcm4): copy the weka mirror to a NEW store and append hfgeou (CM4 map, same grid) and zero
sfdsi/UI/VI. Refuses to touch an existing destination. CPU Beaker job, launch-build-cm4vars-store-daily.sh.
"""

import os
import shutil

import numpy as np
import pandas as pd
import xarray as xr

SRC = "/climate-default/2026-12-23-ufs-replay-ocean-1deg-19level-daily-1994-2023.zarr"
DST = "/climate-default/2026-12-23-ufs-replay-ocean-1deg-19level-daily-1994-2023-cm4vars.zarr"
REF = "/climate-default/2026-10-06-ufs-replay-ocean-1deg-19level-1994-2023-cm4vars.zarr"  # 5-day twin, read only
CM4 = "/climate-default/2026-07-15-om4-picontrol-1deg-ocean-5daily.zarr"
NEW = ("hfgeou", "sfdsi", "UI", "VI")

assert not os.path.exists(DST), f"{DST} exists; not writing into an existing store"
shutil.copytree(SRC, DST)
print("copied", flush=True)
ufs = xr.open_zarr(DST, consolidated=False)
cm4 = xr.open_zarr(CM4, consolidated=False)
assert np.allclose(cm4.lat.values, ufs.lat.values) and np.allclose(
    cm4.lon.values, ufs.lon.values
)
assert not any(v in ufs for v in NEW)
hfgeou = cm4["hfgeou"].load().where(np.isfinite(ufs["deptho"].values))
add = {
    "hfgeou": hfgeou.assign_attrs(
        long_name="Geothermal heat flux (CM4 map, same grid)", units="W m-2", source=CM4
    )
}
zeros = xr.zeros_like(ufs["sea_ice_volume"]).astype("float32")
for v, ln in (
    ("sfdsi", "sea ice salt flux (not in UFS replay; zero)"),
    ("UI", "sea ice x velocity (not in UFS replay; zero)"),
    ("VI", "sea ice y velocity (not in UFS replay; zero)"),
):
    add[v] = zeros.where(np.isfinite(ufs["sea_ice_volume"])).assign_attrs(
        long_name=ln, units=""
    )
xr.Dataset(add).to_zarr(DST, mode="a", consolidated=False)

chk = xr.open_zarr(DST, consolidated=False)
ref = xr.open_zarr(REF, consolidated=False)
t = chk.time.values
print(
    "added:",
    [v for v in NEW if v in chk],
    "| hfgeou ocean mean %.4f" % float(np.nanmean(chk.hfgeou.values)),
)
print(
    "time[0]",
    pd.Timestamp(t[0]),
    "time[-1]",
    pd.Timestamp(t[-1]),
    "n",
    len(t),
    "| vars",
    len(chk.data_vars),
)
assert set(chk.data_vars) == set(ref.data_vars), set(chk.data_vars) ^ set(ref.data_vars)
assert (np.diff(t) == np.timedelta64(1, "D")).all()
np.testing.assert_array_equal(chk.hfgeou.values, ref.hfgeou.values)
# every 5-day stamp is a daily stamp: ocean state identical, fluxes = mean of the 5 daily means
for j in (0, 700, 2174):
    i = int(np.where(t == ref.time.values[j])[0][0])
    assert i == 5 * j + 4, (i, j)
    for v in ("thetao_0", "so_5", "zos", "sea_ice_volume", "sfdsi"):
        np.testing.assert_array_equal(
            chk[v].isel(time=i).values, ref[v].isel(time=j).values
        )
    for v in ("LHTFLsfc", "hfds_total_area"):
        a = chk[v].isel(time=slice(i - 4, i + 1)).mean("time").values
        np.testing.assert_allclose(a, ref[v].isel(time=j).values, rtol=1e-4, atol=1e-3)
print("BUILD_OK", flush=True)
