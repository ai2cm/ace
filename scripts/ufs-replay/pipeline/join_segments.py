"""Join two consecutive 5-day UFS replay ocean stores into one store.

The coupled inference loader takes a single ocean store, so a record extended
with raw_ingest.py (e.g. 1980-1993) has to be joined to the store built from
NOAA's zarrs (1994-2023) before a run can cross from one to the other.

    python join_segments.py <earlier.zarr> <later.zarr> <out.zarr> [--cm4vars]

Either input may be a local path or a gs:// URL.  The stores must hold the same
variables with the same dtypes, the same static fields, and the later store
must start exactly one step after the earlier one ends.  ``--cm4vars`` adds the
CM4 placeholder fields (cm4_fields.py) to both before joining.

The output is zarr v2 with consolidated metadata and one timestep per chunk,
written in blocks of ``--block`` timesteps to bound memory.

The join itself does not make the record continuous: the replay was produced
in segments, and the 1994-01-01 segment start leaves a step in the state
(global-mean sea level about 3 cm).  The printed report quantifies it; train
with windows that do not cross it.
"""

import argparse
import logging

import numpy as np
import pandas as pd
import xarray as xr
from cm4_fields import CM4_OCEAN, add_cm4_fields, load_cm4_hfgeou

REPORT_VARIABLES = (
    "thetao_0",
    "thetao_5",
    "thetao_10",
    "thetao_18",
    "so_0",
    "zos",
    "sst",
    "ocean_sea_ice_fraction",
    "sea_ice_volume",
    "hfds",
)


def open_store(path: str) -> xr.Dataset:
    if path.startswith("gs://"):
        import gcsfs

        return xr.open_zarr(gcsfs.GCSFileSystem().get_mapper(path))
    return xr.open_zarr(path)


def static_names(ds: xr.Dataset) -> list[str]:
    return [v for v in ds.data_vars if "time" not in ds[v].dims]


def check_compatible(
    earlier: xr.Dataset, later: xr.Dataset, static_atol: float = 1e-5
) -> None:
    """Raise if the two stores cannot be concatenated in time."""
    if not (
        np.allclose(earlier.lat, later.lat) and np.allclose(earlier.lon, later.lon)
    ):
        raise ValueError("the stores are on different grids")
    only_earlier = sorted(set(earlier.data_vars) - set(later.data_vars))
    only_later = sorted(set(later.data_vars) - set(earlier.data_vars))
    if only_earlier or only_later:
        raise ValueError(
            f"variable sets differ: only in earlier {only_earlier}, "
            f"only in later {only_later}"
        )
    for v in earlier.data_vars:
        a, b = earlier[v], later[v]
        if a.dims != b.dims or a.dtype != b.dtype:
            raise ValueError(f"{v}: {a.dims} {a.dtype} vs {b.dims} {b.dtype}")
    for v in static_names(earlier):
        a = earlier[v].values.astype("float64")
        b = later[v].values.astype("float64")
        if (np.isnan(a) != np.isnan(b)).any() or (
            a.size and np.nanmax(np.abs(a - b)) > static_atol
        ):
            raise ValueError(f"static field {v} differs between the stores")
    te = pd.DatetimeIndex(earlier.time.values)
    tl = pd.DatetimeIndex(later.time.values)
    steps = set(np.diff(te.values)) | set(np.diff(tl.values))
    if len(steps) != 1:
        raise ValueError("the stores do not share one constant timestep")
    step = steps.pop()
    if tl[0] - te[-1] != step:
        raise ValueError(
            f"later store starts at {tl[0]}, not one step ({pd.Timedelta(step)}) "
            f"after the earlier store's end {te[-1]}"
        )


def join_report(earlier: xr.Dataset, later: xr.Dataset) -> dict[str, tuple]:
    """Area-weighted global mean of the last earlier and first later step, and
    the RMS difference between them, for a few state variables."""
    w = np.cos(np.deg2rad(earlier.lat))
    out = {}
    for v in REPORT_VARIABLES:
        if v not in earlier:
            continue
        a = earlier[v].isel(time=-1).load()
        b = later[v].isel(time=0).load()
        out[v] = (
            float(a.weighted(w).mean()),
            float(b.weighted(w).mean()),
            float(np.sqrt(((a - b) ** 2).weighted(w).mean())),
        )
    return out


def write_joined(
    earlier: xr.Dataset, later: xr.Dataset, out: str, block: int = 73
) -> None:
    nlat, nlon = earlier.sizes["lat"], earlier.sizes["lon"]
    static = static_names(earlier)
    time_varying = [v for v in earlier.data_vars if v not in static]
    encoding: dict = {v: {"chunks": (1, nlat, nlon)} for v in time_varying}
    t0 = pd.Timestamp(earlier.time.values[0])
    encoding["time"] = {
        "units": f"hours since {t0:%Y}-01-01 00:00:00",
        "calendar": "proleptic_gregorian",
        "dtype": "int64",
    }

    def prepare(ds):
        ds = ds[sorted(ds.data_vars)]
        for v in ds.variables:
            ds[v].encoding = {}
        return ds.chunk({"time": 1, "lat": nlat, "lon": nlon})

    first = True
    for source in (earlier, later.drop_vars(static)):
        for i in range(0, source.sizes["time"], block):
            blk = prepare(source.isel(time=slice(i, i + block))).load()
            if first:
                blk.to_zarr(
                    out, mode="w", zarr_format=2, encoding=encoding, consolidated=False
                )
                first = False
            else:
                blk.drop_vars(static_names(blk)).to_zarr(
                    out, append_dim="time", consolidated=False
                )
            logging.info("wrote through %s", str(blk.time.values[-1])[:13])
    import zarr

    zarr.consolidate_metadata(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("earlier")
    ap.add_argument("later")
    ap.add_argument("out")
    ap.add_argument("--cm4vars", action="store_true")
    ap.add_argument("--cm4_ocean", default=CM4_OCEAN)
    ap.add_argument("--block", type=int, default=73)
    a = ap.parse_args()
    earlier, later = open_store(a.earlier), open_store(a.later)
    if a.cm4vars:
        hfgeou = load_cm4_hfgeou(a.cm4_ocean)
        earlier = add_cm4_fields(earlier, hfgeou, a.cm4_ocean)
        later = add_cm4_fields(later, hfgeou, a.cm4_ocean)
    check_compatible(earlier, later)
    for v, (ma, mb, rms) in join_report(earlier, later).items():
        print(
            f"join {v:24s} last earlier: {ma:.5f}  first later: {mb:.5f}  "
            f"rms diff {rms:.4f}",
            flush=True,
        )
    earlier.attrs["history"] = (
        f"join_segments.py: {a.earlier} followed by {a.later}"
        + (f", CM4 placeholder fields from {a.cm4_ocean}" if a.cm4vars else "")
    )
    write_joined(earlier, later, a.out, a.block)
    joined = xr.open_zarr(a.out, consolidated=True)
    t = pd.DatetimeIndex(joined.time.values)
    assert len(set(np.diff(t.values))) == 1
    print("JOIN_DONE", dict(joined.sizes), len(joined.data_vars), t[0], t[-1])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    main()
