"""Hybrid surface fractions for coupling the ERA5 land-snow atmosphere to the UFS ocean.

The snow model reads land_fraction as ERA5 defines it (lakes are not land). With the
UFS/MOM6 land fraction (lakes are land) it loses snow in lake-rich cells within
weeks. The atmosphere only takes the ocean's surface temperature where
ocean_fraction >= 0.5, so ERA5's land fraction can be kept everywhere except where
ERA5 has at least 45% water and MOM6 has no ocean (large lakes and enclosed seas,
125 cells); those are set to land. Sea ice is the UFS ice capped by the water
fraction, and ocean_fraction = 1 - land_fraction - sea_ice_fraction.

The store shares the daily coupled store's time axis and carries the ak/bk scalars,
and is listed first in a merge with it so its fractions take precedence.

    python build_hybrid_fractions.py <gs:// daily coupled store> <gs:// output>
"""

import sys

import gcsfs
import numpy as np
import xarray as xr

ERA = (
    "vcm-ml-intermediate/2026-08-07-era5-1deg-8layer-daily-1940-2025/"
    "2026-08-07-era5-1deg-8layer-daily-1940-2025.zarr"
)
FRAC = (
    "vcm-ml-intermediate/2026-11-29-era5-1deg-6h-ufs-coupled-fractions-1980-2025.zarr"
)


def main(base: str, out: str):
    fs = gcsfs.GCSFileSystem()
    main_store = xr.open_zarr(fs.get_mapper(base.removeprefix("gs://")))
    era_land = xr.open_zarr(fs.get_mapper(ERA))["land_fraction"].values
    sea = xr.open_zarr(fs.get_mapper(FRAC))["sea_surface_fraction"].values
    to_land = (sea == 0) & (era_land <= 0.55)
    land = np.where(to_land, 1.0, era_land).astype("float32")
    print("cells set to land:", int(to_land.sum()), flush=True)
    ice = main_store["sea_ice_fraction"].load().values
    ice = np.minimum(ice, 1.0 - land[None]).astype("float32")
    ocean = np.clip(1.0 - land[None] - ice, 0.0, 1.0).astype("float32")
    dims = ("time", "latitude", "longitude")
    scalars = [v for v in main_store.data_vars if v.startswith(("ak_", "bk_"))]
    ds = main_store[scalars].load()
    ds = ds.assign_coords({d: main_store[d].values for d in dims})
    ds["land_fraction"] = (dims[1:], land, {"units": "1"})
    ds["sea_ice_fraction"] = (dims, ice, {"units": "1"})
    ds["ocean_fraction"] = (dims, ocean, {"units": "1"})
    ds.attrs = {
        "source": "ERA5 land fraction except large lakes without MOM6 ocean (set to "
        f"land); UFS sea ice capped by the water fraction; time axis of {base}"
    }
    enc = {
        v: {"chunks": (360, 180, 360)} for v in ("sea_ice_fraction", "ocean_fraction")
    }
    target = fs.get_mapper(out.removeprefix("gs://"))
    ds.to_zarr(target, mode="w", zarr_format=3, encoding=enc, consolidated=True)
    back = xr.open_zarr(target)
    assert np.array_equal(back.time.values, main_store.time.values)
    assert not np.isnan(back["ocean_fraction"].isel(time=-1).values).any()
    print("done", dict(back.sizes), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
