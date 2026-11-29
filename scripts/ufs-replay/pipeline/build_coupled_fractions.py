"""Surface-fraction store for coupling a 6-hourly ERA5 atmosphere to the 5-day
UFS replay ocean.

The coupled model needs ``land_fraction``, ``sea_ice_fraction`` and
``ocean_fraction`` on the atmosphere's time axis, consistent with the ocean's
land mask.  This builds them from a 5-day UFS ocean store:

* ``land_fraction`` and ``sea_surface_fraction`` are the UFS/MOM6 statics.
* ``sea_ice_fraction`` is the UFS ice concentration times
  ``sea_surface_fraction`` (fraction of the whole cell, NaN where the cell has
  no ocean), linearly interpolated from the 5-day stamps to 6-hourly.  Before
  the first UFS stamp the first value is held; after the last one the
  ``--clim_years`` climatology of the calendar day and hour is used.
* ``ocean_fraction`` is ``1 - land_fraction - sea_ice_fraction``.

The dimensions are named latitude/longitude and the ERA5 store's ``ak_*`` /
``bk_*`` scalars are copied in, because this store goes first in the merged
atmosphere dataset and the merged dataset takes its properties (including the
vertical coordinate) from its first member.  The store must end where the ERA5
store ends: the coupled inference loader runs every merged member to its end.

    python build_coupled_fractions.py <ocean.zarr> <out.zarr> \
        [--start 1980-01-01T00] [--era5 gs://...] [--clim_years 1994 2022]

Written year by year so it fits in a few GB of memory.
"""

import argparse
import logging

import dask.array as da
import numpy as np
import pandas as pd
import xarray as xr
import zarr

ERA5 = "gs://vcm-ml-intermediate/2026-03-19-era5-1deg-8layer-1940-2025.zarr"
TIME_CHUNK = 28
# a leap year: every calendar day and hour has a climatology slot
_REFERENCE_YEAR = pd.date_range("2000-01-01T00:00", "2000-12-31T18:00", freq="6h")


def open_store(path: str) -> xr.Dataset:
    if path.startswith("gs://"):
        import gcsfs

        return xr.open_zarr(gcsfs.GCSFileSystem().get_mapper(path), consolidated=True)
    return xr.open_zarr(path, consolidated=True)


def calendar_slot(times: pd.DatetimeIndex) -> np.ndarray:
    """Index of each time's calendar day and hour in a 6-hourly leap year."""
    return _REFERENCE_YEAR.get_indexer(
        pd.DatetimeIndex([pd.Timestamp(2000, t.month, t.day, t.hour) for t in times])
    )


def interpolate_ice(ice: xr.DataArray, times: pd.DatetimeIndex) -> np.ndarray:
    """Ice concentration at ``times`` (all within or before ``ice``'s record):
    linear in time between the stamps, the first stamp held before it."""
    source = ice.sel(
        time=slice(
            str(times[0] - pd.Timedelta("6D")), str(times[-1] + pd.Timedelta("6D"))
        )
    )
    if source.sizes["time"] < 2:
        source = ice
    out = source.interp(time=times, method="linear")
    # NaN only before the first stamp: hold the first value there
    return out.fillna(ice.isel(time=0)).values.astype("float32")


def fractions(
    ice_concentration: np.ndarray, land_fraction: np.ndarray, sea_surface: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """(sea_ice_fraction, ocean_fraction) of the whole cell."""
    sif = ice_concentration * sea_surface[None]
    sif = np.where(sea_surface[None] > 0, sif, np.nan).astype("float32")
    of = np.clip(1.0 - land_fraction[None] - np.nan_to_num(sif), 0.0, 1.0)
    return sif, of.astype("float32")


def build(ocean_path, out, era5_path, start, clim_years):
    ufs = open_store(ocean_path)
    era = open_store(era5_path)
    lat, lon = era.latitude.values, era.longitude.values
    if not (np.allclose(lat, ufs.lat.values) and np.allclose(lon, ufs.lon.values)):
        raise ValueError("the ocean and ERA5 stores are on different grids")
    nlat, nlon = len(lat), len(lon)
    times = pd.date_range(start, pd.Timestamp(era.time.values[-1]), freq="6h")
    if not np.all(np.isin(times.values, era.time.values)):
        raise ValueError("requested times are not all in the ERA5 store")
    lf = ufs["land_fraction"].load().values.astype("float32")
    ssf = ufs["sea_surface_fraction"].load().values.astype("float32")
    assert np.nanmax(np.abs(lf + ssf - 1)) < 1e-6
    logging.info("loading the 5-day ice concentration")
    ice = ufs["ocean_sea_ice_fraction"].load().fillna(0.0).astype("float32")
    last = pd.Timestamp(ice.time.values[-1])
    akbk = era[[v for v in era.data_vars if v.startswith(("ak_", "bk_"))]].load()
    dims = ("time", "latitude", "longitude")
    empty = da.zeros(
        (len(times), nlat, nlon), dtype="float32", chunks=(TIME_CHUNK, nlat, nlon)
    )
    skeleton = xr.Dataset(
        {
            **{v: ((), akbk[v].values, dict(akbk[v].attrs)) for v in akbk.data_vars},
            "land_fraction": (
                dims[1:],
                lf,
                {"long_name": "land fraction (UFS/MOM6)", "units": "1"},
            ),
            "sea_surface_fraction": (
                dims[1:],
                ssf,
                {"long_name": "ocean fraction of the cell (UFS/MOM6)", "units": "1"},
            ),
            "sea_ice_fraction": (
                dims,
                empty,
                {
                    "long_name": "sea ice fraction of the whole cell (UFS "
                    "concentration x sea_surface_fraction), 5-daily ice linearly "
                    "interpolated to 6-hourly",
                    "units": "1",
                },
            ),
            "ocean_fraction": (
                dims,
                empty,
                {"long_name": "1 - land_fraction - sea_ice_fraction", "units": "1"},
            ),
        },
        coords={"time": times, "latitude": lat, "longitude": lon},
    )
    skeleton.attrs["source"] = (
        f"build_coupled_fractions.py: fractions from {ocean_path} on the time axis "
        f"of {era5_path}; ice after {last} is the {clim_years[0]}-{clim_years[1]} "
        "climatology"
    )
    skeleton.to_zarr(out, mode="w", consolidated=False, compute=False)
    static = ["land_fraction", "sea_surface_fraction", *akbk.data_vars]
    skeleton[static].to_zarr(out, mode="r+", consolidated=False)
    clim_sum = np.zeros((len(_REFERENCE_YEAR), nlat, nlon), dtype="float64")
    clim_count = np.zeros(len(_REFERENCE_YEAR), dtype="int64")
    for year in sorted(set(times.year)):
        idx = np.where(times.year == year)[0]
        i0, i1 = int(idx[0]), int(idx[-1]) + 1
        t = times[i0:i1]
        in_record = t <= last
        conc = np.full((len(t), nlat, nlon), np.nan, dtype="float32")
        if in_record.any():
            conc[in_record] = interpolate_ice(ice, t[in_record])
            if clim_years[0] <= year <= clim_years[1]:
                slots = calendar_slot(t[in_record])
                np.add.at(clim_sum, slots, conc[in_record].astype("float64"))
                np.add.at(clim_count, slots, 1)
        if (~in_record).any():
            if clim_count.min() == 0:
                raise ValueError("the ice climatology years are not all in the record")
            clim = (clim_sum / clim_count[:, None, None]).astype("float32")
            conc[~in_record] = clim[calendar_slot(t[~in_record])]
        assert not np.isnan(conc).any()
        sif, of = fractions(conc, lf, ssf)
        block = xr.Dataset(
            {"sea_ice_fraction": (dims, sif), "ocean_fraction": (dims, of)}
        )
        block.to_zarr(
            out, region={"time": slice(i0, i1)}, mode="r+", consolidated=False
        )
        logging.info("wrote %d (ice max %.4f)", year, float(np.nanmax(sif)))
    zarr.consolidate_metadata(out)


def verify(ocean_path, out):
    """Compare the written store with the ocean store at a few exact UFS stamps
    (reads one variable at a time: a few hundred MB)."""
    chk = xr.open_zarr(out, consolidated=True, chunks=None)
    ice = open_store(ocean_path)["ocean_sea_ice_fraction"]
    ssf = chk["sea_surface_fraction"].values
    lf = chk["land_fraction"].values
    stamps = pd.DatetimeIndex(ice.time.values)
    stamps = stamps[stamps >= pd.Timestamp(chk.time.values[0])]
    for stamp in stamps[[0, len(stamps) // 3, 2 * len(stamps) // 3, -1]]:
        sif = chk["sea_ice_fraction"].sel(time=stamp).values
        of = chk["ocean_fraction"].sel(time=stamp).values
        ref = ice.sel(time=stamp).load().fillna(0).values
        d = np.nan_to_num(sif) / np.where(ssf > 0, ssf, 1) - ref
        total = of + lf + np.nan_to_num(sif)
        if np.abs(d).max() > 1e-5 or np.abs(total - 1).max() > 1e-5:
            raise ValueError(f"fractions inconsistent with the ocean store at {stamp}")
        if (np.isnan(sif) != (ssf == 0)).any() or np.isnan(of).any():
            raise ValueError(f"unexpected NaN pattern at {stamp}")
        print(
            f"{stamp}: max |ice - ufs ice| {np.abs(d).max():.2e}, "
            f"fractions sum {total.min():.6f}..{total.max():.6f}",
            flush=True,
        )
    print("FRACTIONS_DONE", dict(chk.sizes), chk.time.values[0], chk.time.values[-1])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("ocean")
    ap.add_argument("out")
    ap.add_argument("--era5", default=ERA5)
    ap.add_argument(
        "--start",
        default=None,
        help="first 6-hourly time (default: 1 Jan of the ocean store's first year)",
    )
    ap.add_argument("--clim_years", type=int, nargs=2, default=(1994, 2022))
    a = ap.parse_args()
    start = a.start
    if start is None:
        first = pd.Timestamp(open_store(a.ocean).time.values[0])
        start = f"{first.year}-01-01T00:00"
    build(a.ocean, a.out, a.era5, start, tuple(a.clim_years))
    verify(a.ocean, a.out)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    main()
