import datetime
import math
from unittest.mock import Mock

import cftime
import numpy as np
import pytest
import torch
import xarray as xr
from matplotlib.figure import Figure

from fme.ace.aggregator.inference.annual_emd_norm import (
    AnnualEmdNormAggregator,
    AnnualEmdNormMetricConfig,
)
from fme.ace.aggregator.inference.build_context import (
    MetricBuildContext,
    MetricNotSupportedError,
)
from fme.ace.aggregator.inference.data import InferenceBatchData, SubAggregator
from fme.core.device import get_device
from fme.core.distributed import Distributed
from fme.core.histogram import ComparedDynamicHistograms

TIMESTEP = datetime.timedelta(days=1)
N_LAT, N_LON = 4, 8


def _get_time(starts: list[cftime.datetime], n_time: int) -> xr.DataArray:
    return xr.DataArray(
        [[start + i * TIMESTEP for i in range(n_time)] for start in starts],
        dims=["sample", "time"],
    )


def _get_data(
    starts: list[cftime.datetime],
    n_time: int,
    names: tuple[str, ...] = ("a", "b"),
    seed: int = 0,
) -> InferenceBatchData:
    """
    Data whose prediction error differs between variables and grows in time.
    """
    generator = torch.Generator().manual_seed(seed)
    shape = (len(starts), n_time, N_LAT, N_LON)
    growth = torch.linspace(0.0, 1.0, n_time)[None, :, None, None]
    target, prediction = {}, {}
    for i_name, name in enumerate(names):
        target[name] = torch.randn(shape, generator=generator).to(get_device())
        prediction[name] = (
            torch.randn(shape, generator=generator) + (i_name + 1) * growth
        ).to(get_device())
    return InferenceBatchData(
        prediction=prediction,
        target=target,
        time=_get_time(starts, n_time),
        i_time_start=0,
    )


def _record(aggregator: SubAggregator, data: InferenceBatchData, n_window: int = 200):
    n_time = data.time.sizes["time"]
    for i_start in range(0, n_time, n_window):
        window = slice(i_start, i_start + n_window)
        aggregator.record_batch(
            data.replace(
                prediction={k: v[:, window] for k, v in data.prediction.items()},
                target={k: v[:, window] for k, v in data.target.items()},
                time=data.time.isel(time=window),
                i_time_start=i_start,
            )
        )


def _get_year_emd_norm(data: InferenceBatchData, year: int) -> dict[str, float]:
    """
    The metric computed directly from the data of one year.
    """
    in_year = torch.as_tensor(data.time.dt.year.values == year)
    histograms = ComparedDynamicHistograms(n_bins=200)
    histograms.record_batch(
        target={k: v[in_year] for k, v in data.target.items()},
        prediction={k: v[in_year] for k, v in data.prediction.items()},
    )
    return histograms.get_emd_norm()


def _year_start(year: int, month: int = 1, day: int = 1) -> cftime.datetime:
    return cftime.DatetimeNoLeap(year, month, day)


def test_logs_have_series_and_mean_for_each_variable_and_channel_mean():
    aggregator = AnnualEmdNormAggregator(timestep=TIMESTEP)
    _record(aggregator, _get_data([_year_start(2000)], n_time=3 * 365))
    logs = aggregator.get_logs("annual_emd_norm")
    assert set(logs) == {
        f"annual_emd_norm/{kind}/{name}"
        for kind in ("series", "mean")
        for name in ("a", "b", "channel_mean")
    }
    for name in ("a", "b", "channel_mean"):
        assert isinstance(logs[f"annual_emd_norm/series/{name}"], Figure)
        assert isinstance(logs[f"annual_emd_norm/mean/{name}"], float)


def test_values_are_the_emd_norm_of_each_year():
    data = _get_data([_year_start(2000), _year_start(2000)], n_time=3 * 365)
    aggregator = AnnualEmdNormAggregator(timestep=TIMESTEP)
    _record(aggregator, data)
    ds = aggregator.get_dataset()
    np.testing.assert_array_equal(ds["year"].values, [2000, 2001, 2002])
    expected = {year: _get_year_emd_norm(data, year) for year in (2000, 2001, 2002)}
    for name in ("a", "b"):
        np.testing.assert_allclose(
            ds[name].values, [expected[year][name] for year in (2000, 2001, 2002)]
        )
        # the prediction error grows in time, and is larger for b
        assert np.all(np.diff(ds[name].values) > 0)
    assert np.all(ds["b"].values > ds["a"].values)
    np.testing.assert_allclose(
        ds["channel_mean"].values, (ds["a"].values + ds["b"].values) / 2
    )
    logs = aggregator.get_logs("")
    for name in ("a", "b", "channel_mean"):
        assert logs[f"mean/{name}"] == pytest.approx(float(ds[name].mean()))


def test_partial_years_are_not_reported():
    aggregator = AnnualEmdNormAggregator(timestep=TIMESTEP)
    _record(aggregator, _get_data([_year_start(2000, month=7)], n_time=3 * 365))
    ds = aggregator.get_dataset()
    np.testing.assert_array_equal(ds["year"].values, [2001, 2002])


def test_year_starting_a_few_days_late_is_reported():
    aggregator = AnnualEmdNormAggregator(timestep=TIMESTEP)
    _record(aggregator, _get_data([_year_start(2000, day=6)], n_time=2 * 365))
    ds = aggregator.get_dataset()
    np.testing.assert_array_equal(ds["year"].values, [2000, 2001])


def test_year_is_not_reported_if_partial_for_any_sample():
    starts = [_year_start(2000), _year_start(2000, month=7)]
    aggregator = AnnualEmdNormAggregator(timestep=TIMESTEP)
    _record(aggregator, _get_data(starts, n_time=3 * 365))
    ds = aggregator.get_dataset()
    # 2000 is partial for the second sample, 2003 has only its partial year
    np.testing.assert_array_equal(ds["year"].values, [2001, 2002])


def test_years_between_reported_years_are_nan_in_dataset():
    starts = [_year_start(2000), _year_start(2003)]
    aggregator = AnnualEmdNormAggregator(timestep=TIMESTEP)
    _record(aggregator, _get_data(starts, n_time=365))
    ds = aggregator.get_dataset()
    np.testing.assert_array_equal(ds["year"].values, [2000, 2001, 2002, 2003])
    np.testing.assert_array_equal(np.isnan(ds["a"].values), [False, True, True, False])
    logs = aggregator.get_logs("")
    assert logs["mean/a"] == pytest.approx(float(ds["a"].mean(skipna=True)))


def test_repeated_ensemble_members_do_not_change_values():
    single = _get_data([_year_start(2000)], n_time=2 * 365)
    repeated = single.replace(
        prediction={k: v.repeat(3, 1, 1, 1) for k, v in single.prediction.items()},
        target={k: v.repeat(3, 1, 1, 1) for k, v in single.target.items()},
        time=_get_time([_year_start(2000)] * 3, n_time=2 * 365),
    )
    datasets = []
    for data in (single, repeated):
        aggregator = AnnualEmdNormAggregator(timestep=TIMESTEP)
        _record(aggregator, data)
        datasets.append(aggregator.get_dataset())
    xr.testing.assert_allclose(datasets[0], datasets[1])


def test_channel_mean_names_selects_averaged_variables():
    aggregator = AnnualEmdNormAggregator(
        timestep=TIMESTEP, channel_mean_names=["b", "not_recorded"]
    )
    _record(aggregator, _get_data([_year_start(2000)], n_time=2 * 365))
    ds = aggregator.get_dataset()
    np.testing.assert_allclose(ds["channel_mean"].values, ds["b"].values)
    logs = aggregator.get_logs("")
    assert logs["mean/channel_mean"] == pytest.approx(logs["mean/b"])


def test_no_channel_mean_if_no_channel_mean_names_are_recorded():
    aggregator = AnnualEmdNormAggregator(
        timestep=TIMESTEP, channel_mean_names=["not_recorded"]
    )
    _record(aggregator, _get_data([_year_start(2000)], n_time=2 * 365))
    assert set(aggregator.get_logs("")) == {
        "series/a",
        "series/b",
        "mean/a",
        "mean/b",
    }
    assert "channel_mean" not in aggregator.get_dataset()


def test_year_without_finite_prediction_gives_nan_mean():
    data = _get_data([_year_start(2000)], n_time=2 * 365)
    data.prediction["a"][:, 365:] = float("nan")
    aggregator = AnnualEmdNormAggregator(timestep=TIMESTEP)
    _record(aggregator, data)
    ds = aggregator.get_dataset()
    np.testing.assert_array_equal(np.isnan(ds["a"].values), [False, True])
    np.testing.assert_array_equal(np.isnan(ds["b"].values), [False, False])
    np.testing.assert_array_equal(np.isnan(ds["channel_mean"].values), [False, True])
    logs = aggregator.get_logs("")
    assert math.isnan(logs["mean/a"])
    assert math.isnan(logs["mean/channel_mean"])
    assert not math.isnan(logs["mean/b"])


def test_no_logs_without_a_reported_year():
    aggregator = AnnualEmdNormAggregator(timestep=TIMESTEP)
    _record(aggregator, _get_data([_year_start(2000, month=7)], n_time=365))
    assert aggregator.get_logs("annual_emd_norm") == {}
    assert len(aggregator.get_dataset()) == 0


def _get_build_context(n_timesteps: int) -> MetricBuildContext:
    return MetricBuildContext(
        ops=Mock(),
        horizontal_coordinates=Mock(),
        n_timesteps=n_timesteps,
        n_ic_steps=1,
        timestep=TIMESTEP,
        variable_metadata=None,
        channel_mean_names=None,
        monthly_reference_data=None,
        time_mean_reference_data=None,
        initial_time=xr.DataArray(),
    )


def test_config_is_disabled_by_default():
    assert not AnnualEmdNormMetricConfig().enabled


def test_config_requires_more_than_two_years():
    config = AnnualEmdNormMetricConfig(enabled=True)
    with pytest.raises(MetricNotSupportedError):
        config.build(_get_build_context(n_timesteps=730))


def test_config_builds_aggregator_filtered_to_variables():
    config = AnnualEmdNormMetricConfig(enabled=True, variables=["b"])
    aggregator = config.build(_get_build_context(n_timesteps=3 * 365)).aggregator
    assert aggregator is not None
    _record(aggregator, _get_data([_year_start(2000)], n_time=2 * 365))
    assert set(aggregator.get_logs("")) == {
        "series/b",
        "series/channel_mean",
        "mean/b",
        "mean/channel_mean",
    }


def _get_process_data(rank: int) -> InferenceBatchData:
    """
    Data of one process, which starts in a different year in each process so
    that each has a year the others have no data for. The first process
    starts in the middle of a year, so that its last year is a partial year
    which is a full year in the next process.
    """
    start = _year_start(2000 + rank, month=7 if rank == 0 else 1)
    return _get_data([start] * 2, n_time=3 * 365, seed=rank)


@pytest.mark.parallel
def test_values_across_processes_match_single_process():
    dist = Distributed.get_instance()
    n_ranks = dist.total_data_parallel_ranks
    rank = dist.data_parallel_rank
    aggregator = AnnualEmdNormAggregator(timestep=TIMESTEP)
    # processes need not record the same number of batches
    _record(aggregator, _get_process_data(rank), n_window=200 + 100 * rank)
    ds = aggregator.get_dataset()
    logs = aggregator.get_logs("")

    with Distributed.force_non_distributed():
        expected_aggregator = AnnualEmdNormAggregator(timestep=TIMESTEP)
        all_data = [_get_process_data(rank) for rank in range(n_ranks)]
        expected_aggregator.record_batch(
            InferenceBatchData(
                prediction={
                    name: torch.cat([d.prediction[name] for d in all_data])
                    for name in ("a", "b")
                },
                target={
                    name: torch.cat([d.target[name] for d in all_data])
                    for name in ("a", "b")
                },
                time=xr.concat([d.time for d in all_data], dim="sample"),
                i_time_start=0,
            )
        )
        expected_ds = expected_aggregator.get_dataset()
        expected_logs = expected_aggregator.get_logs("")
    if dist.is_root():
        # 2000 and 2003 are partial years of the first process
        last_year = 2002 if n_ranks <= 2 else 2001 + n_ranks
        np.testing.assert_array_equal(
            expected_ds["year"].values, np.arange(2001, last_year + 1)
        )
        if n_ranks > 2:
            assert np.isnan(ds["a"].sel(year=2003))
        xr.testing.assert_allclose(ds, expected_ds)
        for name in ("a", "b", "channel_mean"):
            assert logs[f"mean/{name}"] == pytest.approx(expected_logs[f"mean/{name}"])
    else:
        assert len(ds) == 0
        assert logs == {}
