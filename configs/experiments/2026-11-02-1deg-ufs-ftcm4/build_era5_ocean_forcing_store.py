"""ERA5 surface fluxes as 5-day ocean forcing on the UFS 1deg ocean time axis.

The UFS ocean fine-tune reads its ten surface forcing fields from the UFS store
(FV3 fluxes), but in every coupled stage those inputs are the 5-day means of an
atmosphere model trained on ERA5. This writes a small store with the same ten
names computed from ERA5, to be merged in front of the UFS store so the ocean
is trained on the flux family it is later coupled to. It also carries the UFS
store's static vertical fields.

Windows follow fme.coupled.stepper._get_ocean_forcings: for the ocean step
t -> t + 5 d the atmosphere's 20 six-hourly outputs labelled t + 6 h .. t + 5 d
are averaged. That mean is the forcing at t, except for the radiative fluxes,
which are next-step forcings and so sit at t + 5 d. With W[t] the mean of the
ERA5 labels in (t - 5 d, t]:

    radiative (DLWRFsfc, DSWRFsfc, ULWRFsfc, USWRFsfc)   F[t] = W[t]
    all others                                           F[t] = W[t + 5 d]

The wind stress is minus the ERA5 surface stress (the store's
eastward/northward_surface_wind_stress convention, as in
build_ace2p5_era5_extra.py).

    python build_era5_ocean_forcing_store.py <local out.zarr> [<part> <n_parts>]

Resumable; with <part> <n_parts> several processes share the windows, and a final
call without them consolidates and checks.

    python build_era5_ocean_forcing_store.py --cut <src.zarr> <out.zarr> <first time>
"""

import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import xarray as xr

ERA5 = "gs://vcm-ml-intermediate/2026-03-19-era5-1deg-8layer-1940-2025.zarr"
UFS = (
    "gs://vcm-ml-intermediate/ufs-replay-ocean-1deg-19level-5day/"
    "2026-11-29-ufs-replay-ocean-1deg-19level-1980-2023-cm4vars.zarr"
)
RADIATIVE = ["DLWRFsfc", "DSWRFsfc", "ULWRFsfc", "USWRFsfc"]
# ocean name -> (ERA5 name, scale)
OTHERS = {
    "LHTFLsfc": ("LHTFLsfc", 1.0),
    "SHTFLsfc": ("SHTFLsfc", 1.0),
    "PRATEsfc": ("PRATEsfc", 1.0),
    "total_frozen_precipitation_rate": ("total_frozen_precipitation_rate", 1.0),
    "eastward_surface_wind_stress": ("eastward_surface_stress", -1.0),
    "northward_surface_wind_stress": ("northward_surface_stress", -1.0),
}
N_INNER = 20


def main(out: str, part: int = 0, n_parts: int = 1):
    era = xr.open_zarr(ERA5, chunks=None)
    ufs = xr.open_zarr(UFS)
    assert np.allclose(era.latitude.values, ufs.lat.values)
    assert np.allclose(era.longitude.values, ufs.lon.values)
    times = pd.DatetimeIndex(ufs.time.values)
    n = len(times)
    assert (np.diff(times) == np.timedelta64(5, "D")).all()
    era_times = pd.DatetimeIndex(era.time.values)
    # window ends: every ocean time plus one more, for the last non-radiative value
    ends = times.append(pd.DatetimeIndex([times[-1] + pd.Timedelta("5D")]))
    end_idx = era_times.get_indexer(ends)
    assert (end_idx >= N_INNER).all()

    dims = ("time", "lat", "lon")
    names = RADIATIVE + list(OTHERS)
    skel = xr.Dataset(
        {
            v: (
                dims,
                np.zeros((0, ufs.sizes["lat"], ufs.sizes["lon"]), "float32"),
                {
                    "units": ufs[v].attrs.get("units", ""),
                    "long_name": "ERA5 5-day mean: " + ufs[v].attrs.get("long_name", v),
                },
            )
            for v in names
        },
        coords={"lat": ufs.lat.values, "lon": ufs.lon.values},
    )
    skel.attrs = {
        "source": f"{ERA5}; 5-day means of the 20 six-hourly values ending at each "
        f"window end, on the time axis of {UFS}; radiative fluxes at the window end "
        "(next-step forcing), all others at the window start; wind stress = minus "
        "the ERA5 surface stress",
    }
    import zarr

    root = zarr.open_group(out, mode="a", zarr_format=2)
    if "DLWRFsfc" not in root:
        for v in names:
            a = root.create_array(
                v,
                shape=(n, ufs.sizes["lat"], ufs.sizes["lon"]),
                chunks=(1, ufs.sizes["lat"], ufs.sizes["lon"]),
                dtype="float32",
                fill_value=np.nan,
            )
            a.attrs.update(skel[v].attrs | {"_ARRAY_DIMENSIONS": list(dims)})
        coords = xr.Dataset(
            coords={"time": times, "lat": skel.lat, "lon": skel.lon}, attrs=skel.attrs
        )
        coords.to_zarr(out, mode="a", zarr_format=2, consolidated=False)
    done = root.require_array("_done", shape=(n + 1,), chunks=(1,), dtype="int8")
    done_now = done[:]

    def one(j: int):
        """Window ending at ends[j]: radiative -> index j, others -> index j - 1."""
        if done_now[j] or j % n_parts != part:
            return
        sl = slice(end_idx[j] - N_INNER + 1, end_idx[j] + 1)
        assert era_times[sl][-1] == ends[j] and len(era_times[sl]) == N_INNER
        if j < n:
            for v in RADIATIVE:
                root[v][j] = era[v].isel(time=sl).values.mean(axis=0)
        if j > 0:
            for v, (src, scale) in OTHERS.items():
                root[v][j - 1] = scale * era[src].isel(time=sl).values.mean(axis=0)
        done[j] = 1

    with ThreadPoolExecutor(48) as pool:
        for k, _ in enumerate(pool.map(one, range(n + 1))):
            if k % 100 == 0:
                print("window", k, "of", n + 1, flush=True)
    if not done[:].all():
        print("part", part, "of", n_parts, "finished; rerun without parts", flush=True)
        return
    del root["_done"]  # progress markers only; not an xarray variable
    # A merged dataset takes its vertical coordinate from its first member, so
    # this store carries the UFS store's depth interfaces, level masks and sea
    # floor depth (the heat content corrector integrates over them).
    static = [f"idepth_{k}" for k in range(20)] + [f"mask_{k}" for k in range(19)]
    static += ["deptho", "mask_2d"]
    add = ufs[static].load()
    for v in static:
        add[v].encoding = {}
    add = add.drop_vars([c for c in add.coords if c not in ("lat", "lon")])
    add.to_zarr(out, mode="a", zarr_format=2, consolidated=False)
    zarr.consolidate_metadata(out)
    chk = xr.open_zarr(out)
    assert chk.sizes["time"] == n
    for v in names:
        last = chk[v].isel(time=[1, n // 2, n - 1]).values
        assert np.isfinite(last).all(), v
    print("done", len(chk.data_vars), "variables", n, "times", flush=True)


def cut(src: str, out: str, first: str):
    """Copy of the store from ``first`` on: inline inference data may not be
    subset in the config, so a store used there needs the ocean store's exact
    time axis (the 1994-2023 UFS store starts at 1994-01-05T18).
    """
    ds = xr.open_zarr(src, chunks=None).sel(time=slice(first, None))
    for v in ds.variables:
        ds[v].encoding = {}
    enc = {
        v: {"chunks": (1, ds.sizes["lat"], ds.sizes["lon"])}
        for v in ds.data_vars
        if "time" in ds[v].dims
    }
    ds.attrs["source"] = f"{src} from {first} on; see that store's builder"
    ds.to_zarr(out, mode="w", zarr_format=2, encoding=enc)
    print("cut", ds.sizes["time"], "times from", ds.time.values[0], flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "--cut":
        cut(*sys.argv[2:5])
    else:
        main(sys.argv[1], *(int(x) for x in sys.argv[2:4]))
