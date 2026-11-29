"""Unit tests for the raw per-cycle ingest (raw_ingest.py): which archive file
holds a valid time, and the order of fallback copies.

Runs in the ingest environment (environment-raw-ingest.yaml); skipped where
apache_beam or xesmf are absent.
"""

import datetime
import pathlib
import sys

import pytest

pytest.importorskip("apache_beam")
pytest.importorskip("xesmf")
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import raw_ingest  # noqa: E402

B = raw_ingest.BUCKET


def test_ocean_key_is_first_file_of_next_cycle():
    t = datetime.datetime(1985, 12, 31, 18)
    assert raw_ingest.ocean_key(t) == f"{B}/1986/01/1986010100/ocn_1985_12_31_18.nc"


@pytest.mark.parametrize(
    "valid, fallback, expected",
    [
        ((1980, 2, 14, 12), False, "1980/02/1980021418/bfg_1980021418_fhr00_control"),
        ((1980, 2, 14, 12), True, "1980/02/1980021412/bfg_1980021412_fhr06_control"),
        ((1980, 2, 14, 9), False, "1980/02/1980021412/bfg_1980021412_fhr03_control"),
        ((1980, 2, 14, 9), True, "1980/02/1980021406/bfg_1980021406_fhr09_control"),
        ((1979, 12, 31, 18), False, "1980/01/1980010100/bfg_1980010100_fhr00_control"),
    ],
)
def test_atmo_key(valid, fallback, expected):
    t = datetime.datetime(*valid)
    assert raw_ingest.atmo_key(t, fallback=fallback) == f"{B}/{expected}"


def test_atmo_key_valid_time_is_consistent():
    """Cycle directory HH holds fhrNN valid at HH - 6 + NN, for both copies."""
    t = datetime.datetime(1992, 7, 3, 15)
    for fallback in (False, True):
        name = raw_ingest.atmo_key(t, fallback=fallback).rsplit("/", 1)[-1]
        cycle = datetime.datetime.strptime(name.split("_")[1], "%Y%m%d%H")
        fhr = int(name.split("_fhr")[1][:2])
        assert cycle + datetime.timedelta(hours=fhr - 6) == t


def test_engine_sniffs_netcdf3(tmp_path):
    classic = tmp_path / "classic.nc"
    classic.write_bytes(b"CDF\x02" + b"\0" * 16)
    hdf5 = tmp_path / "hdf5.nc"
    hdf5.write_bytes(b"\x89HDF\r\n\x1a\n" + b"\0" * 16)
    assert raw_ingest._engine(str(classic)) == "netcdf4"
    assert raw_ingest._engine(str(hdf5)) == "h5netcdf"


@pytest.mark.parametrize(
    "n_bad, suffix", [(0, None), (1, ""), (2, "_copy2"), (3, "_copy3")]
)
def test_fallback_order_and_note(monkeypatch, tmp_path, n_bad, suffix):
    """Copies are tried in order primary, previous cycle, then the _prerechunk
    twin of each; a note records any timestep not read from the primary."""
    t = datetime.datetime(1980, 2, 14, 12)
    keys = [raw_ingest.atmo_key(t), raw_ingest.atmo_key(t, fallback=True)]
    keys += [k + "_prerechunk" for k in keys]
    tried = []

    def fake_fetch(fs, key, local):
        tried.append(key)

    def fake_part(local, ta):
        if len(tried) <= n_bad:
            raise KeyError("units")  # what a truncated file raises
        return "dataset"

    monkeypatch.setattr(raw_ingest, "_fetch", fake_fetch)
    monkeypatch.setattr(raw_ingest, "_atmo_part", fake_part)
    note: list = []
    out = raw_ingest._fetch_atmo_part(None, t, str(tmp_path / "x.nc"), note)
    assert out == "dataset"
    assert tried == keys[: n_bad + 1]
    assert note == ([] if suffix is None else [f"19800214T12{suffix}"])


def test_all_copies_bad_raises(monkeypatch, tmp_path):
    monkeypatch.setattr(raw_ingest, "_fetch", lambda fs, key, local: None)

    def bad(local, ta):
        raise KeyError("units")

    monkeypatch.setattr(raw_ingest, "_atmo_part", bad)
    with pytest.raises(KeyError):
        raw_ingest._fetch_atmo_part(
            None, datetime.datetime(1980, 2, 14, 12), str(tmp_path / "x.nc"), []
        )
