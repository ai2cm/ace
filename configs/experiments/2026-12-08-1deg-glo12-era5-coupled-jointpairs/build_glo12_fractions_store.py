# ruff: noqa: E501, UP031
"""Surface-fraction store for coupling the ERA5 1deg 6-hourly atmosphere to the GLO12 1deg ocean (2022-2025).

Adapted from ../2026-11-05-1deg-ufs-era5-coupled-ft/build_fractions_store.py: land_fraction and sea_surface_fraction are the
GLO12 store's statics; sea_ice_fraction = GLO12 ice concentration x sea_surface_fraction (fraction of the whole cell, NaN
where there is no ocean); ocean_fraction = 1 - land_fraction - sea_ice_fraction. The 5-daily ice (stamps 18Z, the derived
cm4vars store's labels) is linearly interpolated to the ERA5 6-hourly stamps, held before the first stamp and after the last.
The store ends exactly where the ERA5 store ends (2025-12-31T18), because the coupled inference loader runs every merged
atmosphere member to its end; dims are latitude/longitude and the ERA5 ak/bk scalars are carried, because the merged
dataset's properties come from the first member and this store goes first in the merge.

    python build_glo12_fractions_store.py <glo12 cm4vars zarr> <out zarr>
"""

import sys

import numpy as np
import pandas as pd
import xarray as xr

src, out = sys.argv[1:3]
g = xr.open_zarr(src, chunks=None)
era = xr.open_zarr(
    "gs://vcm-ml-intermediate/2026-03-19-era5-1deg-8layer-1940-2025.zarr"
)
lat, lon = era.latitude.values, era.longitude.values
assert np.allclose(lat, g.lat.values) and np.allclose(lon, g.lon.values)
times = pd.date_range("2022-06-01T00:00", "2025-12-31T18:00", freq="6h")
assert times[-1] == pd.Timestamp(era.time.values[-1]) and np.all(
    np.isin(times.values, era.time.values)
)
lf = g["land_fraction"].load().values.astype("float32")
ssf = g["sea_surface_fraction"].load().values.astype("float32")
assert np.nanmax(np.abs(lf + ssf - 1)) < 1e-5
sic = g["ocean_sea_ice_fraction"].load().fillna(0.0).astype("float32")
assert pd.Timestamp(sic.time.values[0]).hour == 18
# linear in time by hand (xarray's interp + bfill/ffill needs >27 GB here); np.clip of the index holds the end values
ts = sic.time.values.astype("datetime64[s]").astype("int64")
tq = times.values.astype("datetime64[s]").astype("int64")
i1 = np.clip(np.searchsorted(ts, tq, side="right"), 1, len(ts) - 1)
i0 = i1 - 1
wgt = np.clip((tq - ts[i0]) / (ts[i1] - ts[i0]), 0.0, 1.0).astype("float32")[
    :, None, None
]
sv = sic.values
s6 = sv[i0] * (1 - wgt) + sv[i1] * wgt
del sv
assert not np.isnan(s6).any()
sif = np.where(ssf[None] > 0, s6 * ssf[None], np.nan).astype("float32")
of = np.clip(1.0 - lf[None] - np.nan_to_num(sif), 0.0, 1.0).astype("float32")
akbk = era[[v for v in era.data_vars if v.startswith(("ak_", "bk_"))]].load()
assert len(akbk.data_vars) == 18
ds = xr.Dataset(
    {
        **{v: ((), akbk[v].values, dict(akbk[v].attrs)) for v in akbk.data_vars},
        "land_fraction": (
            ("latitude", "longitude"),
            lf,
            {"long_name": "land fraction (GLO12 1deg build)", "units": "1"},
        ),
        "sea_surface_fraction": (
            ("latitude", "longitude"),
            ssf,
            {
                "long_name": "ocean fraction of the cell (GLO12 1deg build)",
                "units": "1",
            },
        ),
        "sea_ice_fraction": (
            ("time", "latitude", "longitude"),
            sif,
            {
                "long_name": "sea ice fraction of the whole cell (GLO12 concentration x sea_surface_fraction), 5-daily ice linearly interpolated to 6-hourly",
                "units": "1",
            },
        ),
        "ocean_fraction": (
            ("time", "latitude", "longitude"),
            of,
            {"long_name": "1 - land_fraction - sea_ice_fraction", "units": "1"},
        ),
    },
    coords={"time": times, "latitude": lat, "longitude": lon},
)
ds.attrs["source"] = (
    f"fractions from {src} on the ERA5 2026-03-19 1deg 6-hourly time axis"
)
for v in ("sea_ice_fraction", "ocean_fraction"):
    ds[v].encoding = {"chunks": (28, 180, 360)}
ds.to_zarr(out, mode="w", consolidated=True)
chk = xr.open_zarr(out)
for stamp in [
    str(sic.time.values[0])[:16],
    str(sic.time.values[100])[:16],
    str(sic.time.values[-1])[:16],
]:
    s = chk.sel(time=stamp).load()
    d = (
        s.sea_ice_fraction.fillna(0).values / np.where(ssf > 0, ssf, 1)
        - sic.sel(time=stamp).values
    )  # .values: the dims differ (latitude vs lat)
    tot = (s.ocean_fraction + s.land_fraction + s.sea_ice_fraction.fillna(0)).values
    print(
        stamp,
        "max |sif/ssf - glo12 ice| %.2e" % np.nanmax(np.abs(d)),
        "| of+lf+sif in [%.4f, %.4f]" % (np.nanmin(tot), np.nanmax(tot)),
        "| ice NaN cells",
        int(np.isnan(s.sea_ice_fraction.values).sum()),
        "(ssf==0:",
        int((ssf == 0).sum()),
        ")",
        flush=True,
    )
print(
    "done",
    dict(chk.sizes),
    str(chk.time.values[0])[:16],
    str(chk.time.values[-1])[:16],
    flush=True,
)
