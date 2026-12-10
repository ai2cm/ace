import time

import matplotlib.figure
import numpy as np
import pytest
import torch
import xarray as xr

from fme.core.device import get_device
from fme.core.distributed import Distributed
from fme.core.histogram import (
    ComparedDynamicHistograms,
    ComparedDynamicTailsHistograms,
    DynamicHistogram,
    DynamicHistogramAggregator,
    _bin_counts,
    _normalize_histogram,
    earth_movers_distance,
    mean_absolute_deviation_from_median,
    trim_zero_bins,
)
from fme.core.testing import mock_distributed


def test__normalize_histogram():
    counts = np.array(
        [
            1,
            2,
            3,
            4,
        ]
    )
    bin_edges = np.array([0, 1, 2, 3, 5])
    normalized_counts = _normalize_histogram(counts, bin_edges)
    assert sum(np.diff(bin_edges) * normalized_counts) == 1.0


@pytest.mark.parametrize("n_series", [1, 3])
def test_dynamic_histogram_random_values(n_series: int):
    np.random.seed(0)
    n_values = 50_000
    n_window = 100
    # gradually increasing values ensure bins get expanded, with a different
    # range for each series so that the bins must span the range of all series
    data = (
        np.random.uniform(low=0, high=1, size=(n_series, n_values))
        * np.arange(1, n_values + 1)[None, :]
        * np.arange(1, n_series + 1)[:, None]
    )
    histogram = DynamicHistogram(n_series=n_series, n_bins=20)
    start = time.time()
    for i in range(0, n_values, n_window):
        histogram.add(
            [
                torch.as_tensor(data[i_series, i : i + n_window])
                for i_series in range(n_series)
            ]
        )
    end = time.time()
    assert (end - start) < 0.8, "histogram too slow"
    assert np.sum(histogram.counts) == n_series * n_values
    direct_histogram = np.apply_along_axis(
        lambda arr: np.histogram(arr, bins=histogram.bin_edges)[0],
        axis=1,
        arr=data,
    )
    assert np.allclose(histogram.counts, direct_histogram)
    assert histogram.bin_edges is not None
    histogram_range = histogram.bin_edges[-1] - histogram.bin_edges[0]
    value_range = np.max(data) - np.min(data)

    # values may have been doubled to the left and then to the right,
    # and if the values were infinitesmally to the left and right of
    # the existing range when that happens, there will be 3 "empty"
    # sections to the one original "full" section:
    #     [ 0, #, 0, 0]
    # where there could be a value on the rightmost edge of the first
    # and leftmost edge of the third bin, with none outside that range.
    #
    # There should be no way to get a histogram range larger than this,
    # relative to the value range.
    assert histogram_range <= 4.0 * value_range


def test_dynamic_histogram_extends_as_expected():
    histogram = DynamicHistogram(n_series=1, n_bins=8)
    histogram.add([torch.as_tensor([-1.0, 0.0, 1.0])])
    # the narrowest bins with a power of two width which contain the values
    np.testing.assert_array_equal(histogram.bin_edges, np.arange(-2.0, 2.5, 0.5))
    histogram.add([torch.as_tensor([-2.0])])
    # the values still fit in bins of the same width
    np.testing.assert_array_equal(histogram.bin_edges, np.arange(-2.5, 2.0, 0.5))
    histogram.add([torch.as_tensor([27.0])])
    bin_edges = histogram.bin_edges
    np.testing.assert_array_equal(bin_edges, np.arange(-4.0, 32.0, 4.0))
    np.testing.assert_array_equal(
        histogram.counts[0],
        np.histogram([-1.0, 0.0, 1.0, -2.0, 27.0], bins=bin_edges)[0],
    )


@pytest.mark.parametrize("n_bins", [20, 21, 200])
def test_dynamic_histogram_does_not_depend_on_order_of_values(n_bins: int):
    generator = torch.Generator().manual_seed(0)
    # ranges which grow by orders of magnitude, so that bins are combined
    values = [
        10.0**i * torch.randn(1000, generator=generator) + 3.0 * i for i in range(4)
    ]
    histograms = []
    for order in ([0, 1, 2, 3], [3, 2, 1, 0], [1, 3, 0, 2]):
        histogram = DynamicHistogram(n_series=1, n_bins=n_bins)
        for i in order:
            histogram.add([values[i]])
        histograms.append(histogram)
    all_at_once = DynamicHistogram(n_series=1, n_bins=n_bins)
    all_at_once.add([torch.cat(values)])
    bin_edges = all_at_once.bin_edges
    assert bin_edges is not None
    np.testing.assert_array_equal(
        all_at_once.counts[0], np.histogram(torch.cat(values), bins=bin_edges)[0]
    )
    for histogram in histograms:
        np.testing.assert_array_equal(histogram.bin_edges, bin_edges)
        np.testing.assert_array_equal(histogram.counts, all_at_once.counts)


def test_dynamic_histogram_order_independent_for_tiny_negative_values():
    # the negative value underflows to zero when scaled by the bin width
    tiny = torch.as_tensor([-1e-40, 1e-40])
    large = torch.as_tensor([1e10])
    counts = []
    for values in ([tiny, large], [large, tiny]):
        histogram = DynamicHistogram(n_bins=4)
        for value in values:
            histogram.add([value])
        counts.append(histogram.counts)
        bin_edges = histogram.bin_edges
        assert bin_edges is not None
        np.testing.assert_array_equal(histogram.counts[0, bin_edges[1:] <= 0], [1])
    np.testing.assert_array_equal(counts[0], counts[1])


def test_dynamic_histogram_add_after_reading_across_processes():
    histogram = DynamicHistogram(n_bins=4)
    histogram.add([torch.as_tensor([0.0, 1.0], device=get_device())])
    with mock_distributed():
        histogram.get_bin_edges()
    histogram.add([torch.as_tensor([100.0], device=get_device())])
    bin_edges = histogram.bin_edges
    assert bin_edges is not None
    np.testing.assert_array_equal(
        histogram.counts[0], np.histogram([0.0, 1.0, 100.0], bins=bin_edges)[0]
    )


def test_dynamic_histogram_initial_bins_span_all_series():
    histogram = DynamicHistogram(n_series=2, n_bins=200)
    histogram.add([torch.as_tensor([0.0, 1.0]), torch.as_tensor([-3.0, 5.0, 2.0])])
    bin_edges = histogram.bin_edges
    assert bin_edges is not None
    assert bin_edges[0] <= -3.0
    assert bin_edges[-1] >= 5.0
    # at least half of the bins are within the range of the values
    assert bin_edges[-1] - bin_edges[0] < 2.1 * 8.0
    np.testing.assert_array_equal(histogram.counts.sum(axis=1), [2, 3])


def test_dynamic_histogram_extends_all_series_together():
    histogram = DynamicHistogram(n_series=2, n_bins=200)
    histogram.add([torch.as_tensor([-1.0, 1.0]), torch.as_tensor([-1.0, 1.0])])
    # only the second series has a value outside of the existing bins
    histogram.add([torch.as_tensor([0.5]), torch.as_tensor([2.0])])
    bin_edges = histogram.bin_edges
    assert bin_edges is not None
    assert bin_edges[-1] >= 2.0
    for i_series, values in enumerate([[-1.0, 1.0, 0.5], [-1.0, 1.0, 2.0]]):
        np.testing.assert_array_equal(
            histogram.counts[i_series], np.histogram(values, bins=bin_edges)[0]
        )


def test_dynamic_histogram_wrong_number_of_series():
    histogram = DynamicHistogram(n_series=2, n_bins=200)
    with pytest.raises(ValueError, match="2 series"):
        histogram.add([torch.as_tensor([1.0])])


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), -float("inf")])
def test_dynamic_histogram_ignores_non_finite_values(bad_value: float):
    values = torch.as_tensor([0.0, 1.0, 2.0])
    other = torch.as_tensor([0.5, 1.5])
    expected = DynamicHistogram(n_series=2, n_bins=200)
    expected.add([values, other])
    histogram = DynamicHistogram(n_series=2, n_bins=200)
    # non-finite values in one series don't affect it or the other series
    histogram.add([values, torch.as_tensor([0.5, bad_value, 1.5])])
    # a series with no finite values is skipped
    histogram.add([torch.as_tensor([]), torch.as_tensor([bad_value])])
    assert histogram.bin_edges is not None
    np.testing.assert_array_equal(histogram.bin_edges, expected.bin_edges)
    np.testing.assert_array_equal(histogram.counts, expected.counts)


def test_dynamic_histogram_range_larger_than_float32_max():
    # values of both signs give bins with a range that can't be represented
    # in float32, as can happen when a prediction diverges
    histogram = DynamicHistogram(n_series=2, n_bins=200)
    target = 250.0 + 50.0 * torch.rand(64, dtype=torch.float32)
    for bad_value in [-2.0e38, 2.0e38, 3.0e38]:
        prediction = target.clone()
        prediction[0] = bad_value
        histogram.add([target, prediction])
    assert histogram.bin_edges is not None
    assert histogram.bin_edges[-1] - histogram.bin_edges[0] > 3.5e38
    np.testing.assert_array_equal(histogram.counts.sum(axis=1), [3 * 64, 3 * 64])
    np.testing.assert_array_equal(
        histogram.counts[1],
        np.histogram(
            [-2.0e38, 2.0e38, 3.0e38] + [275.0] * (3 * 63), bins=histogram.bin_edges
        )[0],
    )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.int64])
def test_bin_counts_dtypes(dtype: torch.dtype):
    # the bin of this value is not exactly representable in half precision
    values = torch.as_tensor([1000.0]).to(dtype)
    counts = _bin_counts(values, level=-3, start=3, n_bins=20000)
    assert counts.sum() == 1
    assert counts[7997] == 1


def test_bin_counts_counts_values_outside_of_bins_in_end_bins():
    values = torch.as_tensor([-5.0, 0.5, 20.0, 30.0])
    counts = _bin_counts(values, level=0, start=0, n_bins=10)
    np.testing.assert_array_equal(counts, [2, 0, 0, 0, 0, 0, 0, 0, 0, 2])


def test_dynamic_histogram_no_finite_values():
    histogram = DynamicHistogram(n_series=1, n_bins=200)
    histogram.add([torch.as_tensor([float("nan")])])
    assert histogram.bin_edges is None
    assert np.all(np.isnan(histogram.get_bin_edges()))
    assert np.all(histogram.counts == 0)


@pytest.mark.parametrize("value", [1.0, 300.0, 1.0e5, 1.0e12])
def test_histogram_handles_uniform_field(value: float):
    histogram = DynamicHistogram(n_series=1, n_bins=200)
    # has zero range, including after rounding of float32 values
    histogram.add([torch.as_tensor([value, value, value], dtype=torch.float32)])
    histogram.add([torch.as_tensor([value, 2 * value, 3 * value])])  # non-zero range
    assert histogram.counts.sum() == 6


def test_trim_zero_bins_trims_series_together():
    counts = np.array([[0, 0, 1, 2, 0, 0], [0, 3, 0, 0, 0, 0]])
    bin_edges = np.arange(7.0)
    trimmed_counts, trimmed_edges = trim_zero_bins(counts, bin_edges)
    np.testing.assert_array_equal(trimmed_counts, [[0, 1, 2], [3, 0, 0]])
    np.testing.assert_array_equal(trimmed_edges, [1.0, 2.0, 3.0, 4.0])


def test_compared_dynamic_histograms_share_bins():
    torch.manual_seed(0)
    n_bins = 300
    histogram = ComparedDynamicHistograms(n_bins, percentiles=[99.0])
    shape = (2, 3, 8, 16)
    targets, predictions = [], []
    for scale in [1.0, 3.0]:  # bins must be extended for the second batch
        # the prediction has a wider range of values than the target
        # float64 so that values are binned identically to np.histogram
        targets.append(scale * torch.rand(*shape, dtype=torch.float64))
        predictions.append(10.0 * scale * torch.rand(*shape, dtype=torch.float64) - 5.0)
        histogram.record_batch({"x": targets[-1]}, {"x": predictions[-1]})

    histograms = histogram._get_histograms()["x"]
    bin_edges = histograms["target"].bin_edges
    np.testing.assert_array_equal(histograms["prediction"].bin_edges, bin_edges)
    for source_histogram, values in (
        (histograms["target"], targets),
        (histograms["prediction"], predictions),
    ):
        np.testing.assert_array_equal(
            source_histogram.counts,
            np.histogram(torch.cat(values).numpy(), bins=bin_edges)[0],
        )

    wandb_result = histogram.get_wandb()
    bin_width = bin_edges[1] - bin_edges[0]
    for source, values in (("target", targets), ("prediction", predictions)):
        assert wandb_result[f"{source}/99.0th-percentile/x"] == pytest.approx(
            np.percentile(torch.cat(values).numpy(), 99.0), abs=bin_width
        )


def test_compared_dynamic_histograms_dataset():
    torch.manual_seed(0)
    n_bins = 300
    histogram = ComparedDynamicHistograms(n_bins, percentiles=[99.0])
    shape = (2, 8, 16)
    # float64 so that values are binned identically to np.histogram
    target = {"x": torch.rand(*shape, dtype=torch.float64)}
    prediction = {"x": 2.0 * torch.rand(*shape, dtype=torch.float64)}
    histogram.record_batch(target, prediction)
    ds = histogram.get_dataset()
    assert list(ds.coords["source"].values) == ["target", "prediction"]
    assert ds["x"].dims == ("source", "bin")
    assert ds["x"].shape == (2, n_bins)
    assert ds["x_bin_edges"].dims == ("source", "bin_edges")
    assert ds["x_bin_edges"].shape == (2, n_bins + 1)
    np.testing.assert_array_equal(
        ds["x_bin_edges"].sel(source="target").values,
        ds["x_bin_edges"].sel(source="prediction").values,
    )
    for source, data in (("target", target), ("prediction", prediction)):
        np.testing.assert_array_equal(
            ds["x"].sel(source=source).values,
            np.histogram(
                data["x"].numpy(),
                bins=ds["x_bin_edges"].sel(source=source).values,
            )[0],
        )


def test_compared_dynamic_histograms_non_finite_prediction():
    torch.manual_seed(0)
    n_bins = 300
    shape = (2, 8, 16)
    target = {"x": torch.rand(*shape)}
    prediction = {"x": torch.rand(*shape)}
    bad_prediction = {"x": prediction["x"].clone()}
    bad_prediction["x"][0, 0, 0] = float("inf")
    bad_prediction["x"][1, 2, 3] = float("nan")

    expected = ComparedDynamicHistograms(n_bins, percentiles=[99.0])
    expected.record_batch(target, prediction)
    histogram = ComparedDynamicHistograms(n_bins, percentiles=[99.0])
    histogram.record_batch(target, bad_prediction)

    ds, expected_ds = histogram.get_dataset(), expected.get_dataset()
    np.testing.assert_array_equal(ds["x_bin_edges"], expected_ds["x_bin_edges"])
    np.testing.assert_array_equal(
        ds["x"].sel(source="target"), expected_ds["x"].sel(source="target")
    )
    assert ds["x"].sel(source="prediction").sum() == prediction["x"].numel() - 2
    wandb_result = histogram.get_wandb()
    assert wandb_result["target/99.0th-percentile/x"] == pytest.approx(
        expected.get_wandb()["target/99.0th-percentile/x"]
    )
    assert np.isfinite(wandb_result["prediction/99.0th-percentile/x"])


@pytest.mark.parametrize(
    "shape",
    [
        pytest.param((2, 8, 16), id="no_time_dim"),
        pytest.param((2, 1, 8, 16), id="time_dim"),
    ],
)
@pytest.mark.parametrize("percentiles", [[], [99.0], [99.0, 99.99]])
def test_compared_dynamic_histograms(shape, percentiles):
    n_bins = 300
    histogram = ComparedDynamicHistograms(n_bins, percentiles=percentiles)
    target = {"x": torch.ones(*shape), "y": torch.zeros(*shape)}
    prediction = {"x": torch.rand(*shape), "y": torch.rand(*shape)}
    histogram.record_batch(target, prediction)
    wandb_result = histogram.get_wandb()

    percentile_names = []
    for p in percentiles:
        for data_type in ("target", "prediction"):
            for var_name in ("x", "y"):
                percentile_names.append(f"{data_type}/{p}th-percentile/{var_name}")

    assert sorted(list(wandb_result.keys())) == sorted(
        [
            "x",
            "y",
        ]
        + percentile_names
    )
    for var_name in ["x", "y"]:
        for data_type in ["target", "prediction"]:
            assert isinstance(wandb_result[f"{var_name}"], matplotlib.figure.Figure)
            for p in percentiles:
                assert isinstance(
                    wandb_result[f"{data_type}/{p}th-percentile/{var_name}"], float
                )

    ds = histogram.get_dataset()
    assert list(ds.coords["source"].values) == ["target", "prediction"]


def test_compared_dynamic_histograms_prediction_frac_is_prediction_over_target():
    n_bins = 300
    histogram = ComparedDynamicHistograms(
        n_bins,
        percentiles=[99.0],
        compute_percentile_frac=True,
    )
    shape = (2, 8, 16)
    target = {"x": torch.full(shape, 2.0)}
    prediction = {"x": torch.full(shape, 4.0)}
    histogram.record_batch(target, prediction)
    wandb_result = histogram.get_wandb()

    # percentiles are only accurate to within the width of a bin
    assert wandb_result[
        "prediction_frac_of_target/99.0th-percentile/x"
    ] == pytest.approx(2.0, rel=0.01)


@pytest.mark.parametrize(
    "target, prediction",
    [
        pytest.param(
            {"x": torch.ones(2, 8, 16), "y": torch.zeros(2, 8, 16)},
            {},
            id="non_empty_target_empty_prediction",
        ),
        pytest.param(
            {},
            {"x": torch.rand(2, 8, 16), "y": torch.rand(2, 8, 16)},
            id="empty_target_non_empty_prediction",
        ),
        pytest.param({}, {}, id="empty_target_empty_prediction"),
    ],
)
def test_compared_dynamic_histogram_empty_tensor_mapping(target, prediction):
    """
    Test that histogram aggregator handles empty tensor mappings.
    """
    n_bins = 300
    histogram = ComparedDynamicHistograms(n_bins, percentiles=[99.0])

    with pytest.raises(ValueError):
        histogram.record_batch(target, prediction)


def test_compared_dynamic_histogram_varying_variables_with_record_batch():
    n_bins = 300
    histogram = ComparedDynamicHistograms(n_bins, percentiles=[99.0])
    target = {"x": torch.ones(2, 8, 16), "y": torch.zeros(2, 8, 16)}
    prediction = {"x": torch.rand(2, 8, 16), "y": torch.rand(2, 8, 16)}

    # record one batch to set the recorded variables
    histogram.record_batch(target, prediction)

    target_missing_y = {"x": torch.ones(2, 8, 16)}
    prediction_missing_y = {"x": torch.rand(2, 8, 16)}
    target_extra_z = {**target, "z": torch.ones(2, 8, 16)}
    prediction_extra_w = {**prediction, "w": torch.rand(2, 8, 16)}

    # fails on variables missing from inital recorded batch
    with pytest.raises(ValueError):
        histogram.record_batch(target_missing_y, prediction)
    with pytest.raises(ValueError):
        histogram.record_batch(target, prediction_missing_y)

    # ignores non-matching variables
    histogram.record_batch(target_extra_z, prediction_extra_w)


def test_compared_dynamic_histogram_with_nans_record_batch():
    n_bins = 300
    histogram = ComparedDynamicHistograms(n_bins, percentiles=[99.0])

    # record one batch
    target = {"x": torch.ones(2, 2, 8, 16), "y": torch.zeros(2, 2, 8, 16)}
    target["x"][0, 0, 0] = float("nan")
    prediction = {"x": torch.rand(2, 2, 8, 16), "y": torch.rand(2, 2, 8, 16)}
    prediction["x"][0, 0, 0] = float("nan")

    histogram.record_batch(target, prediction)
    wandb_result = histogram.get_wandb()
    assert not np.isnan(wandb_result["target/99.0th-percentile/x"])
    assert not np.isnan(wandb_result["prediction/99.0th-percentile/x"])

    # record another batch with different time dimension size
    target = {"x": torch.ones(2, 1, 8, 16), "y": torch.zeros(2, 1, 8, 16)}
    target["x"][0, 0, 0] = float("nan")
    prediction = {"x": torch.rand(2, 1, 8, 16), "y": torch.rand(2, 1, 8, 16)}
    prediction["x"][0, 0, 0] = float("nan")

    histogram.record_batch(target, prediction)
    wandb_result = histogram.get_wandb()
    assert not np.isnan(wandb_result["target/99.0th-percentile/x"])
    assert not np.isnan(wandb_result["prediction/99.0th-percentile/x"])


@pytest.mark.parametrize(
    "shape",
    [
        pytest.param((2, 8, 16), id="no_time_dim"),
        pytest.param((2, 1, 8, 16), id="time_dim"),
    ],
)
@pytest.mark.parametrize("percentiles", [[], [99.0], [99.0, 99.99]])
def test_dynamic_histogram_aggregator(shape, percentiles):
    n_bins = 300
    histogram = DynamicHistogramAggregator(n_bins, percentiles=percentiles)
    prediction = {"x": torch.rand(*shape), "y": torch.rand(*shape)}
    histogram.record_batch(prediction)
    wandb_result = histogram.get_wandb()

    percentile_names = []
    for p in percentiles:
        for var_name in ("x", "y"):
            percentile_names.append(f"{p}th-percentile/{var_name}")

    assert sorted(list(wandb_result.keys())) == sorted(
        [
            "x",
            "y",
        ]
        + percentile_names
    )
    for var_name in ["x", "y"]:
        assert isinstance(wandb_result[f"{var_name}"], matplotlib.figure.Figure)
        for p in percentiles:
            assert isinstance(wandb_result[f"{p}th-percentile/{var_name}"], float)

    ds = histogram.get_dataset()
    for var in ["x", "y"]:
        assert var in ds
        assert f"{var}_bin_edges" in ds
        assert len(ds[var]) == n_bins


def test_compared_dynamic_tails_histograms():
    n_bins = 300
    histogram = ComparedDynamicTailsHistograms(
        n_bins,
        percentiles=[99.9999],
        two_tailed_variables=["y"],
        left_tailed_variables=["z"],
    )
    shape = (2, 8, 16)
    target = {
        "x": torch.ones(*shape),
        "y": torch.zeros(*shape),
        "z": torch.zeros(*shape),
    }
    prediction = {
        "x": torch.rand(*shape),
        "y": torch.rand(*shape),
        "z": torch.rand(*shape),
    }
    histogram.record_batch(target, prediction)
    wandb_result = histogram.get_wandb()

    for var in ["x", "y"]:
        assert f"99.9999th-percentile/{var}" in wandb_result
        assert f"prediction_frac_of_target/99.9999th-percentile/{var}" in wandb_result
    for var in ["y", "z"]:
        assert f"0.0001th-percentile/{var}" in wandb_result
        assert f"prediction_frac_of_target/0.0001th-percentile/{var}" in wandb_result


def test_compared_dynamic_tails_histograms_share_bins():
    histogram = ComparedDynamicTailsHistograms(n_bins=300, percentiles=[99.0])
    shape = (2, 8, 16)
    histogram.record_batch({"x": torch.rand(*shape)}, {"x": 5.0 * torch.rand(*shape)})
    histograms = histogram._get_histograms()["x"]
    np.testing.assert_array_equal(
        histograms["target"].bin_edges, histograms["prediction"].bin_edges
    )
    ds = histogram.get_dataset()
    np.testing.assert_array_equal(
        ds["x_bin_edges"].sel(source="target"),
        ds["x_bin_edges"].sel(source="prediction"),
    )


def test_compared_dynamic_tails_histograms_prediction_frac_is_prediction_over_target():
    n_bins = 300
    histogram = ComparedDynamicTailsHistograms(
        n_bins,
        percentiles=[99.0],
        left_tailed_variables=["lower"],
    )
    shape = (2, 8, 16)
    target = {
        "upper": torch.full(shape, 2.0),
        "lower": torch.full(shape, 2.0),
    }
    prediction = {
        "upper": torch.full(shape, 4.0),
        "lower": torch.full(shape, 4.0),
    }
    histogram.record_batch(target, prediction)
    wandb_result = histogram.get_wandb()

    # percentiles are only accurate to within the width of a bin
    assert wandb_result[
        "prediction_frac_of_target/99.0th-percentile/upper"
    ] == pytest.approx(2.0, rel=0.01)
    assert wandb_result[
        "prediction_frac_of_target/1.0th-percentile/lower"
    ] == pytest.approx(2.0, rel=0.01)


def test_earth_movers_distance_of_identical_histograms_is_zero():
    counts = np.array([1, 0, 5, 2])
    bin_edges = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    assert earth_movers_distance(counts, counts, bin_edges) == 0.0


def test_earth_movers_distance_of_shifted_histogram_is_the_shift():
    bin_edges = np.linspace(-1.0, 2.0, 7)  # bins of width 0.5
    counts = np.array([3, 1, 4, 0, 0, 0])
    shifted = np.array([0, 0, 0, 3, 1, 4])
    distance = earth_movers_distance(counts, shifted, bin_edges)
    np.testing.assert_allclose(distance, 1.5)


def test_earth_movers_distance_where_cdfs_cross():
    # uniform on [0, 2] against all of the probability uniform on [0.5, 1.5],
    # whose CDFs differ by at most 0.25 and cross at 1.0
    bin_edges = np.array([0.0, 0.5, 1.5, 2.0])
    distance = earth_movers_distance(
        np.array([1, 2, 1]), np.array([0, 1, 0]), bin_edges
    )
    np.testing.assert_allclose(distance, 0.25)


def test_earth_movers_distance_is_symmetric_and_ignores_total_counts():
    rng = np.random.default_rng(0)
    counts_a, counts_b = rng.integers(0, 10, size=(2, 20))
    bin_edges = np.linspace(0.0, 1.0, 21)
    distance = earth_movers_distance(counts_a, counts_b, bin_edges)
    assert distance > 0
    np.testing.assert_allclose(
        earth_movers_distance(counts_b, counts_a, bin_edges), distance
    )
    np.testing.assert_allclose(
        earth_movers_distance(7 * counts_a, counts_b, bin_edges), distance
    )


def test_earth_movers_distance_matches_numerical_integral_of_cdf_difference():
    rng = np.random.default_rng(0)
    counts_a, counts_b = rng.integers(0, 10, size=(2, 20))
    bin_edges = np.cumsum(rng.uniform(0.1, 1.0, size=21))  # uneven bin widths
    x = np.linspace(bin_edges[0], bin_edges[-1], 400001)
    cdf_difference = np.interp(
        x, bin_edges, np.insert(np.cumsum(counts_a) / counts_a.sum(), 0, 0.0)
    ) - np.interp(x, bin_edges, np.insert(np.cumsum(counts_b) / counts_b.sum(), 0, 0.0))
    expected = np.mean(np.abs(cdf_difference)) * (bin_edges[-1] - bin_edges[0])
    np.testing.assert_allclose(
        earth_movers_distance(counts_a, counts_b, bin_edges), expected, rtol=1e-4
    )


def test_earth_movers_distance_of_empty_histogram_is_nan():
    bin_edges = np.array([0.0, 1.0, 2.0])
    assert np.isnan(earth_movers_distance(np.zeros(2), np.ones(2), bin_edges))
    assert np.isnan(earth_movers_distance(np.ones(2), np.zeros(2), bin_edges))


@pytest.mark.parametrize(
    "counts, bin_edges, expected",
    [
        pytest.param([1], [0.0, 1.0], 0.25, id="uniform_one_bin"),
        pytest.param([1, 1, 1, 1], [0.0, 0.25, 0.5, 0.75, 1.0], 0.25, id="uniform"),
        pytest.param([1, 0, 1], [0.0, 1.0, 2.0, 3.0], 1.0, id="two_separated_bins"),
        # median is 0.75, in the middle of the bin [0.5, 1.0], so the mean
        # deviation is 0.25 * 0.5 + 0.5 * 0.125 + 0.25 * 0.75
        pytest.param([1, 2, 1], [0.0, 0.5, 1.0, 2.0], 0.375, id="median_in_bin"),
    ],
)
def test_mean_absolute_deviation_from_median(counts, bin_edges, expected):
    result = mean_absolute_deviation_from_median(np.array(counts), np.array(bin_edges))
    np.testing.assert_allclose(result, expected)


def test_mean_absolute_deviation_from_median_is_distance_to_the_median():
    rng = np.random.default_rng(0)
    bin_edges = np.linspace(0.0, 10.0, 11)
    counts = rng.integers(1, 10, size=10)
    # refine the bins so the median can be given a narrow bin of its own
    fine_edges = np.linspace(0.0, 10.0, 10001)
    fine_counts = np.repeat(counts, 1000)
    deviation = mean_absolute_deviation_from_median(counts, bin_edges)
    np.testing.assert_allclose(
        mean_absolute_deviation_from_median(fine_counts, fine_edges), deviation
    )
    at_median = np.zeros_like(fine_counts)
    i_median = np.argmax(np.cumsum(fine_counts) / fine_counts.sum() > 0.5)
    at_median[i_median] = 1
    np.testing.assert_allclose(
        earth_movers_distance(fine_counts, at_median, fine_edges),
        deviation,
        rtol=1e-3,
    )


def test_mean_absolute_deviation_from_median_of_empty_histogram_is_nan():
    assert np.isnan(
        mean_absolute_deviation_from_median(np.zeros(2), np.array([0.0, 1.0, 2.0]))
    )


def test_compared_dynamic_histograms_emd_norm():
    torch.manual_seed(0)
    target = torch.randn(1000, 1000)
    histograms = ComparedDynamicHistograms(n_bins=200)
    histograms.record_batch(
        target={"same": target, "shifted": target, "median": target},
        prediction={
            "same": target,
            "shifted": target + 0.5,
            "median": torch.zeros_like(target),
        },
    )
    emd_norm = histograms.get_emd_norm()
    assert emd_norm["same"] == 0.0
    # the mean absolute deviation of a standard normal is sqrt(2 / pi)
    np.testing.assert_allclose(emd_norm["shifted"], 0.5 * np.sqrt(np.pi / 2), rtol=0.01)
    # the constant prediction is spread across the bin which contains it
    np.testing.assert_allclose(emd_norm["median"], 1.0, rtol=0.03)


@pytest.mark.parametrize(
    "scale, rtol",
    [
        pytest.param(1024.0, 1e-12, id="power_of_two_scales_bins_exactly"),
        pytest.param(1000.0, 2e-2, id="other_scale_changes_bins"),
    ],
)
def test_compared_dynamic_histograms_emd_norm_is_scale_invariant(scale, rtol):
    torch.manual_seed(0)
    target = torch.randn(100, 100)
    prediction = 1.5 * torch.randn(100, 100) + 0.3
    results = []
    for data_scale in (1.0, scale):
        histograms = ComparedDynamicHistograms(n_bins=200)
        histograms.record_batch(
            target={"a": data_scale * target},
            prediction={"a": data_scale * prediction},
        )
        results.append(histograms.get_emd_norm()["a"])
    np.testing.assert_allclose(results[0], results[1], rtol=rtol)


def test_compared_dynamic_histograms_emd_norm_without_finite_values():
    target = torch.arange(12.0).reshape(3, 4)
    nans = torch.full_like(target, float("nan"))
    histograms = ComparedDynamicHistograms(n_bins=200)
    histograms.record_batch(
        target={"no_target": nans, "no_prediction": target},
        prediction={"no_target": target, "no_prediction": nans},
    )
    emd_norm = histograms.get_emd_norm()
    assert set(emd_norm) == {"no_prediction"}
    assert np.isnan(emd_norm["no_prediction"])


def test_compared_dynamic_histograms_emd_norm_with_extreme_prediction():
    # the extreme value widens the bins until the target is in very few of
    # them, so the value is finite but misses the differences within a bin
    torch.manual_seed(0)
    target = torch.randn(100, 100)
    prediction = target + 0.5
    prediction[0, 0] = 1e6
    histograms = ComparedDynamicHistograms(n_bins=200)
    histograms.record_batch(target={"a": target}, prediction={"a": prediction})
    emd_norm = histograms.get_emd_norm()["a"]
    assert 0.0 < emd_norm < 0.5 * np.sqrt(np.pi / 2)


def test_compared_dynamic_histograms_emd_norm_with_resolved_outlier():
    # an outlier which leaves the target resolved by the bins still counts
    torch.manual_seed(0)
    target = torch.randn(1000, 1000)
    prediction = target.clone()
    prediction[0, :] = 50.0
    histograms = ComparedDynamicHistograms(n_bins=200)
    histograms.record_batch(target={"a": target}, prediction={"a": prediction})
    # 0.1% of the values are moved by about 50
    np.testing.assert_allclose(
        histograms.get_emd_norm()["a"], 0.05 * np.sqrt(np.pi / 2), rtol=0.05
    )


def test_compared_dynamic_histograms_emd_norm_is_finite_for_constant_target():
    target = torch.full((4, 4), 280.0)
    histograms = ComparedDynamicHistograms(n_bins=200)
    histograms.record_batch(target={"a": target}, prediction={"a": target})
    assert histograms.get_emd_norm()["a"] == 0.0
    histograms = ComparedDynamicHistograms(n_bins=200)
    histograms.record_batch(target={"a": target}, prediction={"a": target + 0.1})
    assert np.isfinite(histograms.get_emd_norm()["a"])


def test_compared_dynamic_histograms_emd_norm_raises_without_data():
    with pytest.raises(ValueError, match="No data"):
        ComparedDynamicHistograms(n_bins=200).get_emd_norm()


def test_dynamic_histogram_get_counts_is_reduced_across_processes():
    histogram = DynamicHistogram(n_series=2, n_bins=4)
    values = torch.as_tensor([0.0, 1.0, 2.0, 3.0], device=get_device())
    with mock_distributed(fill_value=3.0):
        histogram.add([values, values])
        local_counts = histogram.counts.copy()
        np.testing.assert_array_equal(histogram.get_counts(), np.full((2, 4), 3))
        # getting the reduced counts must not change the counts of this process
        np.testing.assert_array_equal(histogram.counts, local_counts)
    np.testing.assert_array_equal(histogram.get_counts(), local_counts)


def test_dynamic_histogram_bins_use_range_reduced_across_processes():
    values = torch.as_tensor([0.0, 1.0], device=get_device())
    histogram = DynamicHistogram(n_bins=4)
    histogram.add([values])
    np.testing.assert_array_equal(histogram.bin_edges, [-0.5, 0.0, 0.5, 1.0, 1.5])
    with mock_distributed():
        # the mock reduction of a maximum adds one to it, giving a range
        # from -1 to 2 which needs wider bins
        bin_edges = histogram.get_bin_edges()
    np.testing.assert_array_equal(bin_edges, [-2.0, 0.0, 2.0, 4.0, 6.0])
    # the counts of this process are kept in the bins of all processes
    np.testing.assert_array_equal(histogram.counts, [[0, 2, 0, 0]])


def _process_values(rank: int, i_add: int, n_series: int) -> list[torch.Tensor]:
    """
    Values added by one process, with a range which differs between processes
    and grows between adds so that the bins must be combined.
    """
    generator = torch.Generator().manual_seed(100 * rank + i_add)
    if rank == 0 and i_add == 0:
        return [torch.zeros(0, device=get_device()) for _ in range(n_series)]
    return [
        (
            (10.0**i_add) * (rank + 1) * torch.randn(1000, generator=generator)
            + rank
            + i_series
        ).to(get_device())
        for i_series in range(n_series)
    ]


def _process_n_adds(rank: int) -> int:
    # processes need not add values the same number of times
    return 2 + rank


@pytest.mark.parallel
def test_dynamic_histogram_across_processes_matches_single_process():
    dist = Distributed.get_instance()
    n_ranks = dist.total_data_parallel_ranks
    n_series = 2
    histogram = DynamicHistogram(n_series=n_series, n_bins=20)
    for i_add in range(_process_n_adds(dist.data_parallel_rank)):
        histogram.add(_process_values(dist.data_parallel_rank, i_add, n_series))
    counts = histogram.get_counts()
    bin_edges = histogram.get_bin_edges()

    with Distributed.force_non_distributed():
        expected = DynamicHistogram(n_series=n_series, n_bins=20)
        n_adds = 0
        for rank in range(n_ranks):
            for i_add in range(_process_n_adds(rank)):
                expected.add(_process_values(rank, i_add, n_series))
                n_adds += 1
    np.testing.assert_array_equal(bin_edges, expected.get_bin_edges())
    np.testing.assert_array_equal(counts, expected.counts)
    # the first add of the first process has no values
    assert counts.sum() == n_series * 1000 * (n_adds - 1)


@pytest.mark.parallel
def test_dynamic_histogram_in_process_without_values_gets_bins_of_others():
    dist = Distributed.get_instance()
    histogram = DynamicHistogram(n_bins=20)
    if dist.data_parallel_rank != 0:
        histogram.add([torch.as_tensor([1.0, 2.0], device=get_device())])
    n_with_values = dist.total_data_parallel_ranks - 1
    assert histogram.get_counts().sum() == 2 * n_with_values
    assert np.all(np.isfinite(histogram.get_bin_edges())) == (n_with_values > 0)


@pytest.mark.parallel
def test_dynamic_histogram_without_finite_values_in_any_process():
    histogram = DynamicHistogram(n_bins=20)
    histogram.add([torch.full((3,), float("nan"), device=get_device())])
    assert histogram.get_counts().sum() == 0
    assert np.all(np.isnan(histogram.get_bin_edges()))
    assert histogram.bin_edges is None


@pytest.mark.parallel
def test_compared_dynamic_histograms_across_processes_match_single_process():
    dist = Distributed.get_instance()
    n_ranks = dist.total_data_parallel_ranks

    def get_batch(rank: int) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        generator = torch.Generator().manual_seed(rank)
        target = (rank + 1) * torch.randn(2, 3, 8, 16, generator=generator)
        prediction = target + 0.5 * rank + 0.1
        return {"a": target.to(get_device())}, {"a": prediction.to(get_device())}

    histograms = ComparedDynamicHistograms(n_bins=20)
    histograms.record_batch(*get_batch(dist.data_parallel_rank))
    emd_norm = histograms.get_emd_norm()
    dataset = histograms.get_dataset()

    with Distributed.force_non_distributed():
        expected = ComparedDynamicHistograms(n_bins=20)
        batches = [get_batch(rank) for rank in range(n_ranks)]
        expected.record_batch(
            {"a": torch.cat([target["a"] for target, _ in batches])},
            {"a": torch.cat([prediction["a"] for _, prediction in batches])},
        )
        assert emd_norm == expected.get_emd_norm()
        xr.testing.assert_identical(dataset, expected.get_dataset())
