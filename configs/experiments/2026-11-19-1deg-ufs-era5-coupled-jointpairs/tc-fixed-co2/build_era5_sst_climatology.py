# ruff: noqa: E501
"""ERA5 surface temperature climatology on the ERA5 1deg 6-hourly axis, 1980-2025 (Troy 2026-12-25).

For an atmosphere-only run over a sea surface with a seasonal and diurnal cycle but no year-to-year variability and
no trend. surface_temperature at each time is the 1981-2022 mean of ERA5 surface_temperature for that calendar day
and hour (366 days x 4 hours; 29 February from the leap years), smoothed with a 31-day circular running mean along
the calendar at fixed hour. Written in every cell; the model only reads it over open water after the first step.
The ERA5 ak_*/bk_* scalars are copied in so the store can go first in a merge with the ERA5 store.

    python build_era5_sst_climatology.py <out.zarr>
"""

import sys
from concurrent.futures import ThreadPoolExecutor

import dask.array as da
import numpy as np
import pandas as pd
import xarray as xr
import zarr
from scipy.ndimage import uniform_filter1d

ERA = "gs://vcm-ml-intermediate/2026-03-19-era5-1deg-8layer-1940-2025.zarr"
Y0, Y1 = 1981, 2022
WINDOW = 31
BLOCK = 20
out = sys.argv[1]
e = xr.open_zarr(ERA, chunks=None, storage_options={"token": "cloud"})
times = pd.DatetimeIndex(e.time.values)
assert (np.diff(times.values) == np.timedelta64(6, "h")).all()


def slots(t):
    """Calendar slot (day of a leap year, hour) of each time."""
    doy = np.array(
        [pd.Timestamp(2000, m, d).dayofyear - 1 for m, d in zip(t.month, t.day)]
    )
    assert set(t.hour) <= {0, 6, 12, 18}
    return doy * 4 + t.hour // 6


src = np.where((times.year >= Y0) & (times.year <= Y1))[0]
a0, a1 = int(src[0]), int(src[-1]) + 1
assert a1 - a0 == len(src)
edges = list(range(a0, a1, BLOCK)) + [a1]


def read(k):
    a, b = edges[k], edges[k + 1]
    x = e["surface_temperature"].isel(time=slice(a, b)).values.astype("float64")
    assert np.isfinite(x).all()
    return slots(times[a:b]), x


total = np.zeros((366 * 4, 180, 360))
count = np.zeros(366 * 4)
with ThreadPoolExecutor(32) as p:
    for n, (s, x) in enumerate(p.map(read, range(len(edges) - 1))):
        assert len(set(s)) == len(s)
        total[s] += x
        count[s] += 1
        if n % 300 == 0:
            print("read", n, "of", len(edges) - 1, flush=True)
assert count.min() >= 10 and count.max() == Y1 - Y0 + 1, (count.min(), count.max())
raw = (total / count[:, None, None]).reshape(366, 4, 180, 360)
clim = uniform_filter1d(raw, size=WINDOW, axis=0, mode="wrap").astype("float32")
del total
w = np.cos(np.deg2rad(e.latitude.values))[:, None] * np.ones((1, 360))
print(
    "global mean, raw calendar mean",
    float((raw.mean((0, 1)) * w).sum() / w.sum()),
    "smoothed",
    float((clim.mean((0, 1)) * w).sum() / w.sum()),
    flush=True,
)
print(
    "largest change from smoothing (K)",
    float(np.abs(clim - raw).max()),
    "rms",
    float(np.sqrt(((clim - raw) ** 2).mean())),
    flush=True,
)
clim = clim.reshape(366 * 4, 180, 360)

keep = np.where(times.year >= 1980)[0]
t_out = times[keep]
nt = len(t_out)
full = xr.Dataset(
    {
        "surface_temperature": (
            ("time", "latitude", "longitude"),
            da.zeros((nt, 180, 360), chunks=(BLOCK, 180, 360), dtype="float32"),
            dict(e.surface_temperature.attrs)
            | {
                "note": f"{Y0}-{Y1} calendar-day and hour mean, {WINDOW}-day running mean"
            },
        )
    },
    coords={
        "time": np.asarray(t_out),
        "latitude": e.latitude.values,
        "longitude": e.longitude.values,
    },
    attrs={"description": __doc__, "source": ERA},
)
full.to_zarr(
    out,
    mode="w",
    compute=False,
    zarr_format=2,
    encoding={
        "time": {
            "units": e.time.encoding["units"],
            "calendar": e.time.encoding["calendar"],
            "dtype": "float64",
        },
        "surface_temperature": {"chunks": (BLOCK, 180, 360)},
    },
)
g = zarr.open_group(out, mode="r+")
s_out = slots(t_out)


def write(c):
    a, b = c * BLOCK, min((c + 1) * BLOCK, nt)
    g["surface_temperature"][a:b] = clim[s_out[a:b]]


with ThreadPoolExecutor(16) as p:
    list(p.map(write, range((nt + BLOCK - 1) // BLOCK)))
akbk = e[[v for v in e.data_vars if v.startswith(("ak_", "bk_"))]].load()
assert len(akbk.data_vars) == 18
for v in akbk.data_vars:
    arr = (
        g.create_array(v, shape=(), dtype="float64", fill_value=None)
        if hasattr(g, "create_array")
        else g.create_dataset(v, shape=(), dtype="float64")
    )
    arr[...] = float(akbk[v])
    arr.attrs.update({"_ARRAY_DIMENSIONS": []})
zarr.consolidate_metadata(out)

# checks on the written store
c = xr.open_zarr(out, chunks=None)
assert set(c.data_vars) == {"surface_temperature"} | set(akbk.data_vars)
assert np.array_equal(c.time.values, e.time.values[keep])
rng = np.random.default_rng(0)
for i in sorted(set(rng.choice(nt, 80, replace=False)) | {0, nt - 1}):
    x = c.surface_temperature.isel(time=i).values
    assert np.isfinite(x).all() and np.array_equal(x, clim[s_out[i]]), i
# the same calendar slot in two different years is identical; time mean over 1981-2022 matches ERA5 at sampled cells
i1 = int(np.where(t_out == pd.Timestamp("1985-07-15T12"))[0][0])
i2 = int(np.where(t_out == pd.Timestamp("2015-07-15T12"))[0][0])
assert np.array_equal(
    c.surface_temperature.isel(time=i1).values,
    c.surface_temperature.isel(time=i2).values,
)
sel = (t_out.year >= Y0) & (t_out.year <= Y1)
n_slot = np.bincount(s_out[sel], minlength=366 * 4).astype("float64")
assert np.array_equal(n_slot, count)
cm = np.tensordot(n_slot, clim.astype("float64"), axes=1) / n_slot.sum()
em = np.tensordot(n_slot, raw.reshape(366 * 4, 180, 360), axes=1) / n_slot.sum()
print(
    "1981-2022 time-mean difference, climatology store minus ERA5 (K): max",
    float(np.abs(cm - em).max()),
    flush=True,
)
assert np.abs(cm - em).max() < 0.05
print("BUILD_DONE", nt, "steps", str(t_out[0]), str(t_out[-1]))
