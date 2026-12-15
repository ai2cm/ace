# ruff: noqa: E501
"""Build the CO2 forcing for 1pctCO2 ramps branched from the X6 340-year run's piControl.

inference-config-1pct-own-ic<YYYY>.yaml starts from the 340-year run's restart at
<YYYY>-01-06 (the end of segment <YYYY-20>) and runs 140 years of 1%/yr CO2.
This writes one atmosphere.zarr per start year Y, on the same 6-hourly axis as
the forcing-v2 store's atmosphere.zarr (0151-01-01T06 to 0492-01-01T00), so the
config can keep merging forcing-v2's dswrf.zarr (n_repeats: 341) and reading
its ocean.zarr unchanged:

- t <= Y-01-01T00: forcing-v2's carbon_dioxide (CM4 piControl, 284.262 ppm);
- t > Y-01-01T00: forcing-v2's carbon_dioxide at t + (351 - Y) years, i.e. its
  ramp (CM4 1pctCO2 shifted) moved earlier so it starts at Y-01-01T06; past the
  end of forcing-v2's axis, 1%/yr compounded growth from its last value (only
  reached after the 140 run years);
- land_fraction, lake_fraction, HGTsfc copied from forcing-v2.

Checks: the splice jumps < 0.01 ppm; over the run (to Y+140-01-06) every value
equals forcing-v2's at the shifted time; statics equal forcing-v2's.

Usage: python make_branch_forcing.py <local_output_dir> --start-year Y [--upload]
"""

import argparse
import base64
import hashlib
import os

import gcsfs
import numpy as np
import xarray as xr

BUCKET = "vcm-ml-intermediate"
SRC = f"gs://{BUCKET}/2026-11-25-x6-piC200-1pct140-forcing-v2/atmosphere.zarr"
FIRST_YEAR = 151  # forcing-v2's axis starts 0151-01-01T06
RAMP_YEAR = 351  # forcing-v2's ramp starts 0351-01-01T06
STEPS_PER_YEAR = 1460
RUN_YEARS = 140
SPLICE_TOLERANCE_PPM = 0.01


def dst(year):
    return f"{BUCKET}/2026-11-30-x6-1pct-own-ic{year:04d}-forcing"


def build(out, year):
    assert FIRST_YEAR < year < RAMP_YEAR, year
    src = xr.open_zarr(SRC, use_cftime=True).load()
    v = src["carbon_dioxide"].values.astype(np.float64)
    n = v.size
    start = (year - FIRST_YEAR) * STEPS_PER_YEAR  # index of Y-01-01T06
    shift = (RAMP_YEAR - year) * STEPS_PER_YEAR
    t = src.time.values
    assert (t[start - 1].year, t[start - 1].month, t[start - 1].day, t[start - 1].hour) == (year, 1, 1, 0)
    assert (t[start + shift].year, t[start + shift].hour) == (RAMP_YEAR, 6), t[start + shift]
    idx = np.arange(start, n) + shift
    inside = idx < n
    ramp = np.where(inside, v[np.minimum(idx, n - 1)],
                    v[-1] * 1.01 ** ((idx - n + 1) / STEPS_PER_YEAR))
    new = np.concatenate([v[:start], ramp])
    jump = new[start] - new[start - 1]
    print(f"  Y={year}: piC {new[start - 1]:.4f} ppm -> ramp {new[start]:.4f} ppm (jump {jump:+.4f})")
    assert abs(jump) < SPLICE_TOLERANCE_PPM, jump
    run_end = start + RUN_YEARS * STEPS_PER_YEAR + 20  # to Y+140-01-06
    assert run_end + shift <= n, "run would leave forcing-v2's ramp"
    np.testing.assert_array_equal(new[start:run_end], v[start + shift:run_end + shift])
    ds = src.copy()
    ds["carbon_dioxide"] = (("time",), new.astype(np.float32), src["carbon_dioxide"].attrs)
    ds.attrs["description"] = (
        f"CO2 for a 1pctCO2 ramp branched at {year:04d}-01-06 from the X6 340-year run: CM4 piControl to "
        f"{year:04d}-01-01T00, then forcing-v2's ramp shifted -{RAMP_YEAR - year} years, then 1%/yr growth; "
        "statics copied from forcing-v2. Built by "
        "configs/experiments/cm4_eval/coupled/x6_piC200_1pct140/make_branch_forcing.py."
    )
    for var in ds.variables.values():
        var.encoding = {}
    ds["time"].encoding.update({"units": "hours since 0151-01-01 00:00:00", "dtype": "int64"}, calendar="noleap")
    ds["carbon_dioxide"].encoding["chunks"] = (STEPS_PER_YEAR * 20,)
    path = os.path.join(out, "atmosphere.zarr")
    ds.to_zarr(path, mode="w-")
    back = xr.open_zarr(path, use_cftime=True)
    assert list(back.time.values) == list(t)
    np.testing.assert_array_equal(back["carbon_dioxide"].values, new.astype(np.float32))
    for name in ("land_fraction", "lake_fraction", "HGTsfc"):
        np.testing.assert_array_equal(back[name].values, src[name].values)
    for when in (f"{year:04d}-01-01T00", f"{year:04d}-01-01T06", f"{year + 70:04d}-01-01T00",
                 f"{year + 140:04d}-01-06T00"):
        print(f"  carbon_dioxide at {when}: {float(back.carbon_dioxide.sel(time=when + ':00:00')):.4f} ppm")
    print(f"wrote and verified {path}")


def _md5(p):
    return base64.b64encode(hashlib.md5(open(p, "rb").read()).digest()).decode()


def upload(out, year):
    fs = gcsfs.GCSFileSystem()
    target = dst(year)
    if fs.exists(target):
        raise SystemExit(f"gs://{target} already exists; not overwriting")
    files = []
    for root, _, names in os.walk(out):
        for f in names:
            local = os.path.join(root, f)
            files.append((local, f"{target}/{os.path.relpath(local, out)}"))
    for local, remote in files:
        fs.put_file(local, remote)
    fs.invalidate_cache()
    bad = [r for loc, r in files if fs.info(r).get("md5Hash") != _md5(loc)]
    print(f"uploaded {len(files)} files to gs://{target}; md5 mismatches: {bad}")
    assert not bad


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out")
    parser.add_argument("--start-year", type=int, required=True)
    parser.add_argument("--upload", action="store_true")
    args = parser.parse_args()
    build(args.out, args.start_year)
    if args.upload:
        upload(args.out, args.start_year)
