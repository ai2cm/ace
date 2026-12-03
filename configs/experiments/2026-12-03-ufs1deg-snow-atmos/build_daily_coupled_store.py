"""Daily ERA5 + land-snow atmosphere store for coupling to the UFS 1deg ocean.

The snow model's stores (2026-08-07 ERA5 1deg daily and its land-snow-masked
companion) label each daily mean with the 00Z that ends it. The UFS 5-day ocean
samples are labelled 18Z, and the coupled loader needs the atmosphere to hold the
ocean's first time exactly. This writes a new GCS store whose time axis is the
source's shifted by -6 h (the 4deg ERA5/UFS convention), holding the snow model's
inputs and outputs, with the UFS/MOM6 surface fractions in place of ERA5's.

No field data is recomputed: the source arrays are zarr v3 with 360-day shards, so
whole shards are copied server side to renumbered keys and only the array metadata
(shape) and the time coordinate are rewritten. The fractions are daily means of the
6-hourly UFS-derived fraction store (the four stamps ending at each 18Z label),
with sea ice 0 where there is no ocean.

    python build_daily_coupled_store.py <first yyyy-mm-dd> <last yyyy-mm-dd> <gs://out>
"""

import json
import sys
from concurrent.futures import ThreadPoolExecutor

import gcsfs
import numpy as np
import pandas as pd
import xarray as xr
import zarr

SRC_DIR = "vcm-ml-intermediate/2026-08-07-era5-1deg-8layer-daily-1940-2025"
ERA = f"{SRC_DIR}/2026-08-07-era5-1deg-8layer-daily-1940-2025.zarr"
SNOW = f"{SRC_DIR}/2026-08-07-era5-1deg-8layer-daily-1940-2025-land-snow-masked.zarr"
FRAC = (
    "vcm-ml-intermediate/2026-11-29-era5-1deg-6h-ufs-coupled-fractions-1980-2025.zarr"
)
SHARD = 360
LEVELS = range(8)
ERA_TIME_VARS = (
    ["DSWRFtoa", "global_mean_co2", "PRESsfc", "surface_temperature"]
    + [f"air_temperature_{k}" for k in LEVELS]
    + [f"specific_total_water_{k}" for k in LEVELS]
    + [f"eastward_wind_{k}" for k in LEVELS]
    + [f"northward_wind_{k}" for k in LEVELS]
    + ["TMP2m", "Q2m", "UGRD10m", "VGRD10m", "LHTFLsfc", "SHTFLsfc", "PRATEsfc"]
    + ["ULWRFsfc", "ULWRFtoa", "DLWRFsfc", "DSWRFsfc", "USWRFsfc", "USWRFtoa"]
    + ["tendency_of_total_water_path_due_to_advection", "TMP850", "h500"]
    + ["total_frozen_precipitation_rate", "PRMSL"]
    + ["eastward_surface_stress", "northward_surface_stress"]
)
SNOW_TIME_VARS = ["surface_snow_amount_masked", "surface_snow_area_fraction_masked"]
SNOW_STATIC = [
    "mask_surface_snow_amount_masked",
    "mask_surface_snow_area_fraction_masked",
]


def main(first: str, last: str, out: str):
    out = out.removeprefix("gs://")
    fs = gcsfs.GCSFileSystem()
    era = xr.open_zarr(fs.get_mapper(ERA))
    snow = xr.open_zarr(fs.get_mapper(SNOW))
    assert np.array_equal(era.time.values, snow.time.values)
    old_times = pd.DatetimeIndex(era.time.values)
    # source label of a new 18Z label is 6 h later (the 00Z ending that day's mean)
    i_first = old_times.get_loc(pd.Timestamp(first) + pd.Timedelta("1D"))
    i_last = old_times.get_loc(pd.Timestamp(last) + pd.Timedelta("1D"))
    s0, s1 = i_first // SHARD, i_last // SHARD
    sel = slice(s0 * SHARD, min((s1 + 1) * SHARD, len(old_times)))
    new_times = old_times[sel] - pd.Timedelta("6h")
    n = len(new_times)
    print(f"shards {s0}..{s1}: {n} days, {new_times[0]} .. {new_times[-1]}", flush=True)

    statics = era[
        ["HGTsfc"] + [v for v in era.data_vars if v.startswith(("ak_", "bk_"))]
    ]
    statics = statics.load()
    skel = xr.merge([statics, snow[SNOW_STATIC].load()])
    skel = skel.assign_coords(time=new_times)
    skel.attrs = {
        "source": f"gs://{ERA} and gs://{SNOW}, time labels shifted by -6 h; surface "
        f"fractions from gs://{FRAC} (UFS/MOM6), daily means of the four 6-hourly "
        "stamps ending at each label",
    }
    store = fs.get_mapper(out)
    skel.to_zarr(store, mode="w", consolidated=False, zarr_format=3)
    print("skeleton written", flush=True)

    jobs = []
    for root, names in ((ERA, ERA_TIME_VARS), (SNOW, SNOW_TIME_VARS)):
        for v in names:
            meta = json.loads(fs.cat(f"{root}/{v}/zarr.json"))
            assert meta["dimension_names"][0] == "time", v
            assert meta["chunk_grid"]["configuration"]["chunk_shape"][0] == SHARD, v
            meta["shape"][0] = n
            fs.pipe(f"{out}/{v}/zarr.json", json.dumps(meta).encode())
            tail = "/".join("0" for _ in meta["shape"][1:])
            for s in range(s0, s1 + 1):
                key = f"c/{s}" + (f"/{tail}" if tail else "")
                new_key = f"c/{s - s0}" + (f"/{tail}" if tail else "")
                jobs.append((f"{root}/{v}/{key}", f"{out}/{v}/{new_key}"))

    def copy(job):
        src, dst = job
        if not fs.exists(src):
            return f"missing {src}"
        fs.copy(src, dst)
        return None

    with ThreadPoolExecutor(32) as pool:
        problems = [r for r in pool.map(copy, jobs) if r]
    print(
        f"copied {len(jobs) - len(problems)} shards, {len(problems)} missing",
        flush=True,
    )
    for p in problems[:20]:
        print(p)
    assert not problems

    frac = xr.open_zarr(fs.get_mapper(FRAC))
    lf = frac["land_fraction"].load()
    assert np.allclose(frac.latitude.values, era.latitude.values)
    six = pd.date_range(new_times[0] - pd.Timedelta("18h"), new_times[-1], freq="6h")
    year_blocks = sorted(set(new_times.year))
    pieces: dict[str, list[np.ndarray]] = {"sea_ice_fraction": [], "ocean_fraction": []}
    for y in year_blocks:
        t6 = six[
            np.isin(
                six.floor("D") + pd.Timedelta("18h"), new_times[new_times.year == y]
            )
        ]
        ice = frac["sea_ice_fraction"].sel(time=t6).load().fillna(0.0).values
        ice = ice.reshape(-1, 4, *ice.shape[1:]).mean(axis=1).astype("float32")
        pieces["sea_ice_fraction"].append(ice)
        pieces["ocean_fraction"].append(
            np.clip(1.0 - lf.values[None] - ice, 0.0, 1.0).astype("float32")
        )
        print("fractions", y, ice.shape, flush=True)
    dims = ("time", "latitude", "longitude")
    ice_all = np.concatenate(pieces["sea_ice_fraction"])
    ocean_all = np.concatenate(pieces["ocean_fraction"])
    ice_attrs = {
        "units": "1",
        "long_name": "sea ice fraction of the whole cell (UFS), 0 where no ocean",
    }
    ocean_attrs = {"units": "1", "long_name": "1 - land_fraction - sea_ice_fraction"}
    land_attrs = {"units": "1", "long_name": "land fraction (UFS/MOM6)"}
    fr = xr.Dataset(
        {
            "land_fraction": (dims[1:], lf.values.astype("float32"), land_attrs),
            "sea_ice_fraction": (dims, ice_all, ice_attrs),
            "ocean_fraction": (dims, ocean_all, ocean_attrs),
        },
        coords={
            "time": new_times,
            "latitude": era.latitude.values,
            "longitude": era.longitude.values,
        },
    )
    assert fr.sizes["time"] == n
    enc = {
        v: {"chunks": (SHARD, 180, 360)} for v in ("sea_ice_fraction", "ocean_fraction")
    }
    fr.to_zarr(store, mode="a", consolidated=False, zarr_format=3, encoding=enc)
    zarr.consolidate_metadata(store)
    print("done", flush=True)

    new = xr.open_zarr(fs.get_mapper(out))
    for v in (
        "TMP2m",
        "surface_snow_amount_masked",
        "global_mean_co2",
        "air_temperature_3",
    ):
        src = snow if v in snow else era
        for i in (0, n // 2, n - 1):
            a = new[v].isel(time=i).values
            b = src[v].sel(time=new_times[i] + pd.Timedelta("6h")).values
            assert np.array_equal(a, b, equal_nan=True), (v, i)
    print(
        "verified against the source at shifted labels;",
        len(new.data_vars),
        "variables",
    )


if __name__ == "__main__":
    main(*sys.argv[1:4])
