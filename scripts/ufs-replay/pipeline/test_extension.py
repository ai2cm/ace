"""Unit tests for the record-extension steps downstream of the raw ingest:
5-day window phase, CM4 placeholder fields, joining two stores, and the coupled
surface-fraction store."""

import pathlib
import sys

import numpy as np
import pandas as pd
import pytest
import xarray as xr

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import build_coupled_fractions as fr  # noqa: E402
import cm4_fields  # noqa: E402
import join_segments  # noqa: E402

NLAT, NLON = 4, 8
LAT = np.linspace(-67.5, 67.5, NLAT)
LON = np.linspace(22.5, 337.5, NLON)


def ocean_store(times, offset=0.0, seed=0):
    rng = np.random.default_rng(seed)
    land = np.zeros((NLAT, NLON), bool)
    land[0, :2] = True
    shape = (len(times), NLAT, NLON)

    def field(scale=1.0):
        return np.where(land, np.nan, offset + scale * rng.random(shape)).astype(
            "float32"
        )

    dims = ("time", "lat", "lon")
    return xr.Dataset(
        {
            "thetao_0": (dims, field()),
            "zos": (dims, field(0.1)),
            "sea_ice_volume": (dims, field()),
            "ocean_sea_ice_fraction": (dims, field()),
            "deptho": (("lat", "lon"), np.where(land, np.nan, 4000.0)),
            "land_fraction": (("lat", "lon"), land.astype("float32")),
            "sea_surface_fraction": (("lat", "lon"), (~land).astype("float32")),
        },
        coords={"time": times, "lat": LAT, "lon": LON},
    )


def test_first_window_start_is_in_phase_with_the_1994_store():
    pytest.importorskip("dacite")
    import raw_ingest_5day as r5

    start = r5.first_window_start(pd.Timestamp("1980-01-01T00"), 20)
    assert start == pd.Timestamp("1980-01-05T00")
    # the window starting there ends on a 5-day stamp of the reference store
    end = start + 19 * r5.STEP
    assert end == pd.Timestamp("1980-01-09T18")
    assert (r5.REFERENCE_WINDOW_END - end) % pd.Timedelta(days=5) == pd.Timedelta(0)
    # a series that already starts on a window start is not shifted
    assert r5.first_window_start(start, 20) == start
    # periods after the reference store are handled too
    late = r5.first_window_start(pd.Timestamp("2024-01-01T00"), 20)
    assert late >= pd.Timestamp("2024-01-01T00")
    assert (late - (r5.REFERENCE_WINDOW_END + r5.STEP)) % pd.Timedelta(
        days=5
    ) == pd.Timedelta(0)


def test_add_cm4_fields():
    ds = ocean_store(pd.date_range("1993-12-21T18", periods=3, freq="5D"))
    hf = xr.DataArray(
        np.full((NLAT, NLON), 0.08),
        coords={"lat": LAT, "lon": LON},
        dims=("lat", "lon"),
    )
    out = cm4_fields.add_cm4_fields(ds, hf)
    land = np.isnan(ds["deptho"].values)
    assert np.isnan(out["hfgeou"].values[land]).all()
    assert (out["hfgeou"].values[~land] == 0.08).all()
    for name in ("sfdsi", "UI", "VI"):
        assert out[name].dims == ("time", "lat", "lon")
        assert (out[name].values[:, ~land] == 0).all()
        assert np.isnan(out[name].values[:, land]).all()
    assert "hfgeou" not in ds  # the input is not modified
    with pytest.raises(ValueError):
        cm4_fields.add_cm4_fields(ds, hf.assign_coords(lat=LAT + 1))


def test_join_round_trip(tmp_path):
    a = ocean_store(pd.date_range("1993-12-21T18", periods=3, freq="5D"), seed=1)
    b = ocean_store(pd.date_range("1994-01-05T18", periods=4, freq="5D"), 0.5, seed=2)
    join_segments.check_compatible(a, b)
    report = join_segments.join_report(a, b)
    assert report["thetao_0"][1] - report["thetao_0"][0] == pytest.approx(0.5, abs=0.3)
    out = str(tmp_path / "joined.zarr")
    join_segments.write_joined(a, b, out, block=2)
    joined = xr.open_zarr(out, consolidated=True)
    assert joined.sizes["time"] == 7
    assert (np.diff(joined.time.values) == np.timedelta64(5, "D")).all()
    np.testing.assert_array_equal(joined["zos"].values[:3], a["zos"].values)
    np.testing.assert_array_equal(joined["zos"].values[3:], b["zos"].values)
    np.testing.assert_array_equal(joined["deptho"].values, a["deptho"].values)
    assert joined["zos"].encoding["chunks"] == (1, NLAT, NLON)


def test_join_rejects_incompatible_stores():
    a = ocean_store(pd.date_range("1993-12-21T18", periods=3, freq="5D"))
    gap = ocean_store(pd.date_range("1994-01-10T18", periods=3, freq="5D"))
    with pytest.raises(ValueError, match="one step"):
        join_segments.check_compatible(a, gap)
    b = ocean_store(pd.date_range("1994-01-05T18", periods=3, freq="5D"))
    with pytest.raises(ValueError, match="variable sets"):
        join_segments.check_compatible(a, b.drop_vars("zos"))
    mask = b.copy()
    mask["deptho"] = mask["deptho"].fillna(10.0)
    with pytest.raises(ValueError, match="static field deptho"):
        join_segments.check_compatible(a, mask)
    with pytest.raises(ValueError, match="thetao_0"):
        join_segments.check_compatible(a, b.assign(thetao_0=b.thetao_0.astype("f8")))


def test_interpolate_ice_is_linear_and_holds_the_first_stamp():
    stamps = pd.date_range("1980-01-09T18", periods=3, freq="5D")
    ice = xr.DataArray(
        np.array([0.0, 1.0, 0.5])[:, None, None] * np.ones((1, 2, 2), "float32"),
        coords={"time": stamps},
        dims=("time", "lat", "lon"),
    )
    times = pd.date_range("1980-01-01T00", "1980-01-19T18", freq="6h")
    out = fr.interpolate_ice(ice, times)[:, 0, 0]
    assert (out[times <= stamps[0]] == 0.0).all()
    assert out[times == stamps[1]][0] == pytest.approx(1.0)
    mid = stamps[0] + pd.Timedelta(days=2.5)
    assert out[times == mid][0] == pytest.approx(0.5)
    assert out[-1] == pytest.approx(0.5)


def test_fractions_sum_to_one():
    land = np.array([[0.0, 0.3, 1.0]], "float32")
    sea = 1 - land
    conc = np.array([[[0.5, 0.5, 0.0]]], "float32")
    sif, of = fr.fractions(conc, land, sea)
    np.testing.assert_allclose(sif[0, 0, :2], [0.5, 0.35])
    assert np.isnan(sif[0, 0, 2])  # no ocean in the cell
    np.testing.assert_allclose(of + land[None] + np.nan_to_num(sif), 1.0, atol=1e-6)


def test_calendar_slot_handles_leap_days():
    t = pd.DatetimeIndex(["2001-03-01T00", "2004-02-29T06", "2004-03-01T00"])
    slots = fr.calendar_slot(t)
    assert slots[0] == slots[2]
    assert slots[1] == slots[0] - 3


def test_build_and_verify_fraction_store(tmp_path):
    ocean = ocean_store(pd.date_range("1980-01-09T18", "1982-12-30T18", freq="5D"))
    ocean_path = str(tmp_path / "ocean.zarr")
    ocean.to_zarr(ocean_path, consolidated=True)
    times = pd.date_range("1980-01-01T00", "1983-12-31T18", freq="6h")
    era = xr.Dataset(
        {
            "PRESsfc": (
                ("time", "latitude", "longitude"),
                np.zeros((len(times), NLAT, NLON), "float32"),
            ),
            **{f"ak_{i}": ((), float(i)) for i in range(3)},
            **{f"bk_{i}": ((), float(i)) for i in range(3)},
        },
        coords={"time": times, "latitude": LAT, "longitude": LON},
    )
    era_path = str(tmp_path / "era5.zarr")
    era.to_zarr(era_path, consolidated=True)
    out = str(tmp_path / "fractions.zarr")
    fr.build(ocean_path, out, era_path, "1980-01-01T00", (1980, 1982))
    fr.verify(ocean_path, out)
    ds = xr.open_zarr(out, consolidated=True)
    assert pd.Timestamp(ds.time.values[-1]) == times[-1]
    assert {"ak_0", "bk_2", "land_fraction", "ocean_fraction"} <= set(ds.data_vars)
    # after the ocean record ends the ice is the calendar-day climatology
    a = ds["sea_ice_fraction"].sel(time="1983-07-01T00").values
    clim = np.mean(
        [
            ds["sea_ice_fraction"].sel(time=f"{y}-07-01T00").values
            for y in (1980, 1981, 1982)
        ],
        axis=0,
    )
    np.testing.assert_allclose(a, clim, atol=1e-6, equal_nan=True)
