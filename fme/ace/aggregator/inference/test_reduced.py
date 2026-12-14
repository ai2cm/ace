import numpy as np
import pytest
import torch

import fme
from fme.ace.aggregator.inference.data import InferenceBatchData, make_dummy_time
from fme.ace.aggregator.inference.reduced import (
    AreaWeightedReducedMetric,
    MeanAggregator,
    SingleTargetMeanAggregator,
)
from fme.core.area_weights_provider import OceanAreaWeightsProvider
from fme.core.constants import SPHERE_AREA_M2
from fme.core.device import get_device
from fme.core.gridded_ops import LatLonOperations
from fme.core.typing_ import TensorDict, TensorMapping


def test_area_weighted_reduced_metric_includes_later_window_starts():
    """
    The area weighted reduced metric should assume that the start
    of a window is always recorded, as we clip it before calling.
    """

    def compute_metric(
        truth: TensorMapping, predicted: TensorMapping, weights=None, dim=()
    ) -> TensorDict:
        return {name: truth[name].mean(dim=(2, 3)) for name in truth}

    metric = AreaWeightedReducedMetric(
        device=get_device(),
        compute_metric=compute_metric,
        n_timesteps=7,
    )

    data = torch.ones([2, 3, 4, 4], device=get_device())
    data_dict = {"var1": data}
    metric.record(data_dict, data_dict, 0)
    data_nan = data.clone()
    data_nan[:, 0, :, :] = np.nan
    data_dict_nan = {"var1": data_nan}
    metric.record(data_dict_nan, data_dict_nan, 2)
    metric.record(data_dict_nan, data_dict_nan, 4)
    result_dict = metric.get()
    assert "var1" in result_dict
    result = result_dict["var1"].cpu().numpy()
    # assert tensor is all ones
    assert np.sum(np.isnan(result)) == 2
    assert np.isnan(result[2])
    assert np.isnan(result[4])


def test_single_target_mean_aggregator():
    """
    The area weighted reduced metric should assume that the start
    of a window is always recorded, as we clip it before calling.
    """
    n_sample = 10
    n_time_per_window = 22
    n_window = 3
    nx = 2
    ny = 2
    area_weights = torch.ones(nx, ny).to(fme.get_device())
    torch.manual_seed(0)

    agg = SingleTargetMeanAggregator(
        gridded_operations=LatLonOperations(area_weights),
        n_timesteps=n_time_per_window * n_window,
    )
    data_a = torch.randn(n_sample, n_time_per_window, nx, ny, device=get_device())
    for i in range(n_window):
        prediction = {
            "a": data_a[:, i * n_time_per_window : (i + 1) * n_time_per_window]
        }
        n_time_actual = next(iter(prediction.values())).shape[1]
        batch_data = InferenceBatchData(
            prediction=prediction,
            prediction_norm={},
            target=None,
            target_norm=None,
            time=make_dummy_time(n_sample, n_time_actual),
            i_time_start=i * n_time_per_window,
        )
        agg.record_batch(data=batch_data)

    logs = agg.get_logs(label="test")
    assert "test/series" in logs
    ds = agg.get_dataset()
    for i in range(1, data_a.shape[1]):
        raw_variable = data_a[:, i]
        raw_global_mean = raw_variable.mean().cpu().numpy()
        raw_global_std = (
            raw_variable.std(dim=(1, 2), correction=0).mean().cpu().numpy()
        )  # metrics are mean over batch
        np.testing.assert_allclose(
            raw_global_std,
            ds["weighted_std_gen-a"].isel(forecast_step=i).values.item(),
            rtol=1e-5,
        )
        np.testing.assert_allclose(
            raw_global_mean,
            ds["weighted_mean_gen-a"].isel(forecast_step=i).values.item(),
            rtol=1e-5,
        )


def _record_mean_aggregator(
    agg: MeanAggregator, data: TensorMapping, n_time: int, n_sample: int
):
    agg.record_batch(
        InferenceBatchData(
            prediction=data,
            prediction_norm=data,
            target=data,
            target_norm=data,
            time=make_dummy_time(n_sample, n_time),
            i_time_start=0,
        )
    )


def test_mean_aggregator_reduction_area_closes_totals():
    """total(v) = mean(v) x A(v) for a per-cell-area and an ocean variable."""
    torch.manual_seed(0)
    n_sample, n_time, nlat, nlon = 2, 3, 4, 8
    areacello = 1e10 * (0.5 + torch.rand(nlat, nlon, dtype=torch.float64))
    s = torch.rand(nlat, nlon, dtype=torch.float64)
    s[:, 0] = 0.0
    provider = OceanAreaWeightsProvider(areacello, s)
    ops = LatLonOperations(
        torch.ones(nlat, nlon), area_weights_provider=provider.to(get_device())
    )
    agg = MeanAggregator(ops, target="denorm", n_timesteps=n_time)
    data = {
        "net_energy_flux_into_ocean_column": torch.randn(
            n_sample, n_time, nlat, nlon, dtype=torch.float64
        ),
        "thetao_0": torch.randn(n_sample, n_time, nlat, nlon, dtype=torch.float64),
    }
    data = {k: v.to(get_device()) for k, v in data.items()}
    _record_mean_aggregator(agg, data, n_time, n_sample)
    ds = agg.get_dataset()
    fraction = {
        "net_energy_flux_into_ocean_column": (s > 0).to(s.dtype),
        "thetao_0": s,
    }
    for name, f in fraction.items():
        da = ds[f"weighted_mean_gen-{name}"]
        assert da.attrs["area_weighting"] == "per_name"
        np.testing.assert_allclose(
            da.attrs["reduction_area_m2"], float((areacello * f).sum()), rtol=1e-12
        )
        total = (areacello * f * data[name].cpu()).sum(dim=(-2, -1)).mean(dim=0)
        np.testing.assert_allclose(
            da.values * da.attrs["reduction_area_m2"], total.numpy(), rtol=1e-10
        )


@pytest.mark.parametrize("with_provider", [True, False])
def test_mean_aggregators_log_area_weighting_on_first_slice(with_provider: bool):
    n_sample, n_time, nlat, nlon = 2, 3, 4, 8
    areacello = torch.full((nlat, nlon), 2e10, dtype=torch.float64)
    s = torch.ones(nlat, nlon, dtype=torch.float64)
    if with_provider:
        ops = LatLonOperations(
            torch.ones(nlat, nlon),
            area_weights_provider=OceanAreaWeightsProvider(areacello, s).to(
                get_device()
            ),
        )
        marker, area = "per_name", float(areacello.sum())
    else:
        ops = LatLonOperations(torch.ones(nlat, nlon))
        marker, area = "cos_lat", SPHERE_AREA_M2 * nlat * nlon
    data = {"a": torch.randn(n_sample, n_time, nlat, nlon, device=get_device())}
    mean_agg = MeanAggregator(ops, target="denorm", n_timesteps=n_time)
    _record_mean_aggregator(mean_agg, data, n_time, n_sample)
    single_agg = SingleTargetMeanAggregator(ops, n_timesteps=n_time)
    single_agg.record_batch(
        InferenceBatchData(
            prediction=data,
            prediction_norm={},
            target=None,
            target_norm=None,
            time=make_dummy_time(n_sample, n_time),
            i_time_start=0,
        )
    )
    aggregators: list[MeanAggregator | SingleTargetMeanAggregator] = [
        mean_agg,
        single_agg,
    ]
    for agg in aggregators:
        first = agg.get_logs(label="mean", step_slice=slice(0, 1))
        assert first[f"mean/area_weighting/{marker}"] == 1.0
        np.testing.assert_allclose(first["mean/reduction_area_m2/a"], area, rtol=1e-6)
        later = agg.get_logs(label="mean", step_slice=slice(1, 2))
        assert not any("area_weighting" in k or "reduction_area" in k for k in later)
        assert agg.get_dataset()["weighted_mean_gen-a"].attrs["area_weighting"] == (
            marker
        )
