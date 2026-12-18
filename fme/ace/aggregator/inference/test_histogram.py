"""Tests for the inference-side histogram aggregator wrapper.

The core histogram machinery lives in ``fme.core.histogram`` and is
covered by ``fme/core/test_histogram.py``. The wrapper here adds the
``percentile_variables`` allowlist that gates which variables' tail
percentile metrics get emitted into the W&B run — useful when the
histogram plot is wanted cohort-wide but the noisy 99.9999th-
percentile keys are only worth tracking for a small variable list
(precipitation, etc.).
"""

import math

import pytest
import torch

import fme
from fme.ace.aggregator.inference.data import InferenceBatchData, make_dummy_time
from fme.ace.aggregator.inference.histogram import (
    HistogramAggregator,
    HistogramMetricConfig,
)


def _batch_two_vars(nlat: int = 8, nlon: int = 16) -> InferenceBatchData:
    rng = torch.Generator(device=fme.get_device()).manual_seed(0)
    data = {
        "PRATEsfc": torch.rand(
            (2, 3, nlat, nlon), generator=rng, device=fme.get_device()
        ),
        "TMP2m": torch.rand((2, 3, nlat, nlon), generator=rng, device=fme.get_device())
        + 280,
    }
    return InferenceBatchData(
        prediction=data,
        prediction_norm={},
        target=data,
        target_norm={},
        time=make_dummy_time(2, 3),
        i_time_start=0,
    )


def test_histogram_aggregator_percentile_variables_none_is_default():
    """Default ``percentile_variables=None`` emits percentile keys for
    every variable the underlying ``ComparedDynamicHistograms`` reports
    on — backwards-compatible behaviour."""
    agg = HistogramAggregator()
    agg.record_batch(_batch_two_vars())
    logs = agg.get_logs("hist")
    pct_keys = [k for k in logs if "th-percentile/" in k]
    fields = {k.rsplit("/", 1)[-1] for k in pct_keys}
    assert "PRATEsfc" in fields
    assert "TMP2m" in fields


def test_histogram_aggregator_percentile_variables_filters():
    """An allowlist drops percentile keys for variables not in it. The
    histogram-plot keys (non-``th-percentile`` entries) are left in
    place for every variable — distribution shape stays observable
    cohort-wide while tail-percentile noise is restricted."""
    agg = HistogramAggregator(percentile_variables=["PRATEsfc"])
    agg.record_batch(_batch_two_vars())
    logs = agg.get_logs("hist")

    pct_keys = [k for k in logs if "th-percentile/" in k]
    fields = {k.rsplit("/", 1)[-1] for k in pct_keys}
    assert fields == {"PRATEsfc"}, fields  # only PRATEsfc

    # Histogram-plot keys for both variables still present.
    plot_keys = [k for k in logs if "th-percentile/" not in k]
    plot_fields = {k.rsplit("/", 1)[-1] for k in plot_keys}
    assert "PRATEsfc" in plot_fields
    assert "TMP2m" in plot_fields


def test_histogram_aggregator_percentile_variables_empty_drops_all():
    """An empty allowlist drops every percentile key but leaves the
    histogram plots in place. Useful when histograms are wanted as
    visual sanity checks but no scalar tail metric is desired."""
    agg = HistogramAggregator(percentile_variables=[])
    agg.record_batch(_batch_two_vars())
    logs = agg.get_logs("hist")
    pct_keys = [k for k in logs if "th-percentile/" in k]
    assert pct_keys == []
    # Plots survive.
    assert any("hist/PRATEsfc" == k or k.endswith("/PRATEsfc") for k in logs)


def test_histogram_config_raises_if_percentile_variables_not_subset_of_variables():
    with pytest.raises(ValueError, match="percentile_variables contains names not in"):
        HistogramMetricConfig(
            variables=["TMP2m"],
            percentile_variables=["TMP2m", "PRATEsfc"],
        )


def _batch(target: dict[str, torch.Tensor], prediction: dict[str, torch.Tensor]):
    return InferenceBatchData(
        prediction=prediction,
        prediction_norm={},
        target=target,
        target_norm={},
        time=make_dummy_time(2, 3),
        i_time_start=0,
    )


def _emd_norm_batch() -> InferenceBatchData:
    rng = torch.Generator(device=fme.get_device()).manual_seed(0)
    target = {
        name: torch.rand((2, 3, 8, 16), generator=rng, device=fme.get_device())
        for name in ("a", "b", "c")
    }
    prediction = {"a": target["a"], "b": target["b"] + 0.25, "c": target["c"] + 1.0}
    return _batch(target, prediction)


def test_histogram_aggregator_emd_norm():
    agg = HistogramAggregator()
    agg.record_batch(_emd_norm_batch())
    logs = agg.get_logs("hist")
    assert logs["hist/emd_norm/a"] == 0.0
    # uniform on [0, 1] has a mean absolute deviation from its median of 0.25
    assert logs["hist/emd_norm/b"] == pytest.approx(1.0, rel=0.05)
    assert logs["hist/emd_norm/c"] == pytest.approx(4.0, rel=0.05)
    assert logs["hist/emd_norm/channel_mean"] == pytest.approx(
        (logs["hist/emd_norm/b"] + logs["hist/emd_norm/c"]) / 3
    )


def test_histogram_aggregator_emd_norm_channel_mean_names():
    agg = HistogramAggregator(channel_mean_names=["b", "c", "not_recorded"])
    agg.record_batch(_emd_norm_batch())
    logs = agg.get_logs("hist")
    assert {k for k in logs if "emd_norm" in k} == {
        "hist/emd_norm/a",
        "hist/emd_norm/b",
        "hist/emd_norm/c",
        "hist/emd_norm/channel_mean",
    }
    assert logs["hist/emd_norm/channel_mean"] == pytest.approx(
        (logs["hist/emd_norm/b"] + logs["hist/emd_norm/c"]) / 2
    )


def test_histogram_aggregator_emd_norm_ignores_variables_without_target_values():
    batch = _emd_norm_batch()
    target = dict(batch.target)
    target["c"] = torch.full_like(target["c"], float("nan"))
    agg = HistogramAggregator()
    agg.record_batch(_batch(target, dict(batch.prediction)))
    logs = agg.get_logs("hist")
    assert "hist/emd_norm/c" not in logs
    assert logs["hist/emd_norm/channel_mean"] == pytest.approx(
        logs["hist/emd_norm/b"] / 2
    )


def test_histogram_aggregator_emd_norm_channel_mean_is_nan_if_any_variable_is():
    batch = _emd_norm_batch()
    prediction = dict(batch.prediction)
    prediction["c"] = torch.full_like(prediction["c"], float("nan"))
    agg = HistogramAggregator()
    agg.record_batch(_batch(dict(batch.target), prediction))
    logs = agg.get_logs("hist")
    assert logs["hist/emd_norm/a"] == 0.0
    assert math.isnan(logs["hist/emd_norm/c"])
    assert math.isnan(logs["hist/emd_norm/channel_mean"])


def test_histogram_aggregator_emd_norm_no_channel_mean_without_names():
    agg = HistogramAggregator(channel_mean_names=["not_recorded"])
    agg.record_batch(_emd_norm_batch())
    logs = agg.get_logs("hist")
    assert "hist/emd_norm/a" in logs
    assert "hist/emd_norm/channel_mean" not in logs
