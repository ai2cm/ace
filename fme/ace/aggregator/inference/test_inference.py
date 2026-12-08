import datetime

import numpy as np
import pytest
import torch
import xarray as xr

from fme.ace.aggregator.inference import InferenceAggregatorConfig
from fme.ace.data_loading.batch_data import PairedData
from fme.core.device import get_device

from .test_evaluator import get_ds_info

TIMESTEP = datetime.timedelta(hours=6)


def get_zero_time(shape, dims):
    return xr.DataArray(np.zeros(shape, dtype="datetime64[ns]"), dims=dims)


def test_logs_labels_exist():
    n_sample = 10
    n_time = 22
    nx = 2
    ny = 2
    ds_info = get_ds_info(nx, ny)
    agg = InferenceAggregatorConfig().build(ds_info, n_time, save_diagnostics=False)
    target_data = {"a": torch.randn(n_sample, n_time, nx, ny, device=get_device())}
    gen_data = {"a": torch.randn(n_sample, n_time, nx, ny, device=get_device())}
    time = get_zero_time(shape=[n_sample, n_time], dims=["sample", "time"])
    logs = agg.record_batch(
        PairedData.new_on_device(
            reference=target_data,
            prediction=gen_data,
            time=time,
            labels=None,
        ),
    )
    assert len(logs) == n_time
    expected_step_keys = [
        "mean/forecast_step",
        "mean/weighted_mean_gen/a",
        "mean/weighted_std_gen/a",
    ]
    # area weighting keys are logged once, with the first slice's scalars
    area_weighting_keys = {"mean/area_weighting/cos_lat", "mean/reduction_area_m2/a"}
    for log in logs:
        for key in expected_step_keys:
            assert key in log, key
        assert set(log).difference(expected_step_keys) <= area_weighting_keys
    assert area_weighting_keys <= set(logs[-1])
    summary = agg.get_summary()
    expected_summary_keys = ["time_mean/gen_map/a", "annual/a", "power_spectrum/a"]
    for key in expected_summary_keys:
        assert key in summary.logs, key
    assert len(summary.logs) == len(expected_summary_keys), set(
        summary.logs
    ).difference(expected_summary_keys)
    assert summary.loss is None


def test_logs_labels_exist_with_reference_time_means(tmp_path):
    n_sample = 10
    n_time = 22
    nx = 2
    ny = 2
    ds_info = get_ds_info(nx, ny)
    reference_time_means = xr.Dataset(
        {
            "a": xr.DataArray(
                np.random.randn(ny, nx).astype(np.float32),
                dims=["grid_yt", "grid_xt"],
            )
        }
    )
    ref_path = str(tmp_path / "reference_time_means.nc")
    reference_time_means.to_netcdf(ref_path)
    agg = InferenceAggregatorConfig(time_mean_reference_data=ref_path).build(
        ds_info,
        n_time,
        save_diagnostics=False,
    )
    target_data = {"a": torch.randn(n_sample, n_time, nx, ny, device=get_device())}
    gen_data = {"a": torch.randn(n_sample, n_time, nx, ny, device=get_device())}
    time = get_zero_time(shape=[n_sample, n_time], dims=["sample", "time"])
    logs = agg.record_batch(
        PairedData.new_on_device(
            reference=target_data,
            prediction=gen_data,
            time=time,
            labels=None,
        ),
    )
    assert len(logs) == n_time
    expected_step_keys = [
        "mean/forecast_step",
        "mean/weighted_mean_gen/a",
        "mean/weighted_std_gen/a",
    ]
    # area weighting keys are logged once, with the first slice's scalars
    area_weighting_keys = {"mean/area_weighting/cos_lat", "mean/reduction_area_m2/a"}
    for log in logs:
        for key in expected_step_keys:
            assert key in log, key
        assert set(log).difference(expected_step_keys) <= area_weighting_keys
    assert area_weighting_keys <= set(logs[-1])
    summary_logs = agg.get_summary_logs()
    expected_summary_keys = [
        "time_mean/gen_map/a",
        "time_mean/ref_bias_map/a",
        "time_mean/ref_bias/a",
        "time_mean/ref_rmse/a",
        "annual/a",
        "power_spectrum/a",
    ]
    for key in expected_summary_keys:
        assert key in summary_logs, key
    assert len(summary_logs) == len(expected_summary_keys), set(
        summary_logs
    ).difference(expected_summary_keys)


def test_flush_diagnostics(tmpdir):
    nx, ny, n_sample, n_time = 2, 2, 10, 21
    ds_info = get_ds_info(nx, ny)
    agg = InferenceAggregatorConfig().build(ds_info, n_time, output_dir=str(tmpdir))
    target_data = {"a": torch.randn(n_sample, n_time, nx, ny, device=get_device())}
    gen_data = {"a": torch.randn(n_sample, n_time, nx, ny, device=get_device())}
    time = get_zero_time(shape=[n_sample, n_time], dims=["sample", "time"])
    agg.record_batch(
        data=PairedData.new_on_device(
            prediction=gen_data,
            reference=target_data,
            time=time,
            labels=None,
        ),
    )
    agg.flush_diagnostics()
    expected_files = [  # note: time-dependent aggregators not tested here
        "mean",
        "time_mean",
    ]
    for file in expected_files:
        assert (tmpdir / f"{file}_diagnostics.nc").exists()


def test_agg_raises_without_output_dir():
    ds_info = get_ds_info(nx=2, ny=2)
    with pytest.raises(
        ValueError, match="Output directory must be set to save diagnostics"
    ):
        InferenceAggregatorConfig().build(
            ds_info,
            n_timesteps=1,
            save_diagnostics=True,
            output_dir=None,
        )
