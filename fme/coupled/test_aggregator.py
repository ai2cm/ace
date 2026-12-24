import datetime
import pathlib

import cftime
import numpy as np
import pytest
import torch
import xarray as xr

from fme.ace.aggregator.inference.step_diagnostics import StepDiagnosticsMetricConfig
from fme.ace.aggregator.inference.test_evaluator import get_zero_time
from fme.ace.aggregator.one_step.main import (
    OneStepAggregatorConfig,
    OneStepSnapshotMetricConfig,
)
from fme.ace.data_loading.batch_data import PairedData
from fme.ace.stepper import TrainOutput
from fme.ace.testing import DimSizes, MonthlyReferenceData
from fme.core.coordinates import DimSize, LatLonCoordinates
from fme.core.dataset_info import DatasetInfo
from fme.core.device import get_device
from fme.core.step.step_diagnostics import StepDiagnostics
from fme.core.typing_ import EnsembleTensorDict
from fme.coupled.aggregator import (
    InferenceAggregatorConfig,
    InferenceEvaluatorAggregatorConfig,
    OneStepAggregator,
    _combine_logs,
)
from fme.coupled.data_loading.batch_data import CoupledPairedData
from fme.coupled.dataset_info import CoupledDatasetInfo
from fme.coupled.stepper import CoupledTrainOutput

TIMESTEP = datetime.timedelta(days=5)


@pytest.mark.parametrize(
    "ocean_logs, atmos_logs, expected_logs",
    [
        ([{}], [{}], [{}]),  # empty gives empty
        (  # initial condition
            [
                {"mean/forecast_step": 0, "o": 0},
            ],
            [
                {"mean/forecast_step": 0, "a": 0},
            ],
            [
                {"mean/forecast_step": 0, "o": 0, "a": 0},
            ],
        ),
        (  # doubled inner timestep frequency
            [
                {"mean/forecast_step": 1, "o": 1},
                {"mean/forecast_step": 2, "o": 2},
            ],
            [
                {"mean/forecast_step": 1, "a": 1},
                {"mean/forecast_step": 2, "a": 2},
                {"mean/forecast_step": 3, "a": 3},
                {"mean/forecast_step": 4, "a": 4},
            ],
            [
                {"mean/forecast_step": 1, "a": 1},
                {"mean/forecast_step": 2, "o": 1, "a": 2},
                {"mean/forecast_step": 3, "a": 3},
                {"mean/forecast_step": 4, "o": 2, "a": 4},
            ],
        ),
        (  # tripled inner timestep frequency
            [
                {"mean/forecast_step": 1, "o": 1},
                {"mean/forecast_step": 2, "o": 2},
            ],
            [
                {"mean/forecast_step": 1, "a": 1},
                {"mean/forecast_step": 2, "a": 2},
                {"mean/forecast_step": 3, "a": 3},
                {"mean/forecast_step": 4, "a": 4},
                {"mean/forecast_step": 5, "a": 5},
                {"mean/forecast_step": 6, "a": 6},
            ],
            [
                {"mean/forecast_step": 1, "a": 1},
                {"mean/forecast_step": 2, "a": 2},
                {"mean/forecast_step": 3, "o": 1, "a": 3},
                {"mean/forecast_step": 4, "a": 4},
                {"mean/forecast_step": 5, "a": 5},
                {"mean/forecast_step": 6, "o": 2, "a": 6},
            ],
        ),
        (  # start from larger step
            [
                {"mean/forecast_step": 3, "o": 3},
                {"mean/forecast_step": 4, "o": 4},
            ],
            [
                {"mean/forecast_step": 5, "a": 5},
                {"mean/forecast_step": 6, "a": 6},
                {"mean/forecast_step": 7, "a": 7},
                {"mean/forecast_step": 8, "a": 8},
            ],
            [
                {"mean/forecast_step": 5, "a": 5},
                {"mean/forecast_step": 6, "o": 3, "a": 6},
                {"mean/forecast_step": 7, "a": 7},
                {"mean/forecast_step": 8, "o": 4, "a": 8},
            ],
        ),
        (  # misaligned forecast steps
            [
                {"mean/forecast_step": 1, "o": 1},
                {"mean/forecast_step": 3, "o": 2},
            ],
            [
                {"mean/forecast_step": 1, "a": 1},
                {"mean/forecast_step": 2, "a": 2},
                {"mean/forecast_step": 3, "a": 3},
                {"mean/forecast_step": 4, "a": 4},
            ],
            "ocean step (3)",
        ),
    ],
)
def test_combine_logs(ocean_logs, atmos_logs, expected_logs):
    ratio = len(atmos_logs) // len(ocean_logs)
    if isinstance(expected_logs, str):
        with pytest.raises(AssertionError) as err:
            _combine_logs(ocean_logs, atmos_logs, ratio)
        assert expected_logs in str(err)
    else:
        result = _combine_logs(ocean_logs, atmos_logs, ratio)
        assert result == expected_logs


def test_inference_logs_labels_exist(tmpdir):
    n_sample = 2
    # include initial condition
    n_time = 73 * 2 + 1
    nx = 2
    ny = 2
    nz = 3

    initial_time = get_zero_time(shape=[n_sample, 0], dims=["sample", "time"])

    reference_time_means = xr.Dataset(
        {
            "ocean_var": xr.DataArray(
                np.random.randn(ny, nx).astype(np.float32),
                dims=["lat", "lon"],
            ),
            "atmos_var": xr.DataArray(
                np.random.randn(ny, nx).astype(np.float32),
                dims=["lat", "lon"],
            ),
        }
    )

    monthly_reference_data = MonthlyReferenceData(
        path=pathlib.Path(tmpdir),
        names=["ocean_var", "atmos_var"],
        dim_sizes=DimSizes(
            n_time=48,
            horizontal=[DimSize("lat", nx), DimSize("lon", ny)],
            nz_interface=nz + 1,
        ),
        n_ensemble=3,
    )
    time_mean_path = str(pathlib.Path(tmpdir) / "time_mean_reference.nc")
    reference_time_means.to_netcdf(time_mean_path)
    coord = LatLonCoordinates(lon=torch.arange(nx), lat=torch.arange(ny))
    info = CoupledDatasetInfo(
        ocean=DatasetInfo(horizontal_coordinates=coord, timestep=TIMESTEP),
        atmosphere=DatasetInfo(horizontal_coordinates=coord, timestep=TIMESTEP),
    )
    output_dir = pathlib.Path(tmpdir) / "output"
    aggregator_config = InferenceEvaluatorAggregatorConfig(
        log_video=True,
        log_zonal_mean_images=True,
        time_mean_reference_data=time_mean_path,
        monthly_reference_data=str(monthly_reference_data.data_filename),
    )
    agg = aggregator_config.build(
        dataset_info=info,
        n_timesteps_ocean=n_time,
        n_timesteps_atmosphere=n_time,
        initial_time=initial_time,
        ocean_normalize=lambda x, apply_mean=True: dict(x),
        atmosphere_normalize=lambda x, apply_mean=True: dict(x),
        output_dir=str(output_dir),
    )

    time = xr.DataArray(
        [
            [
                (cftime.DatetimeProlepticGregorian(2000, 1, 1) + i * TIMESTEP)
                for i in range(n_time)
            ]
            for _ in range(n_sample)
        ],
        dims=["sample", "time"],
    )

    coupled_data = CoupledPairedData(
        ocean_data=PairedData.new_on_device(
            prediction={
                "ocean_var": torch.randn(n_sample, n_time, nx, ny, device=get_device())
            },
            reference={
                "ocean_var": torch.randn(n_sample, n_time, nx, ny, device=get_device())
            },
            time=time,
            labels=None,
        ),
        atmosphere_data=PairedData.new_on_device(
            prediction={
                "atmos_var": torch.randn(n_sample, n_time, nx, ny, device=get_device())
            },
            reference={
                "atmos_var": torch.randn(n_sample, n_time, nx, ny, device=get_device())
            },
            time=time,
            labels=None,
        ),
    )

    logs = agg.record_batch(data=coupled_data)
    assert len(logs) == n_time
    for i, log in enumerate(logs):
        assert "mean/forecast_step" in log
        assert log["mean/forecast_step"] == i
        assert "mean/weighted_bias/ocean_var" in log
        assert "mean/weighted_bias/atmos_var" in log

    summary = agg.get_summary()
    summary_logs = summary.logs
    expected_keys = [
        # ocean-specific keys
        "annual/ocean_var",
        "annual/r2/ocean_var_gen",
        "annual/r2/ocean_var_target",
        "annual/rmse/ocean_var",
        "annual/crps/ocean_var",
        "mean_step_20/weighted_rmse/ocean_var",
        "mean_step_20_norm/weighted_rmse/ocean_var",
        "mean_step_20_norm/weighted_rmse/ocean_channel_mean",
        "mean_step_20/weighted_bias/ocean_var",
        "mean_step_20/weighted_grad_mag_percent_diff/ocean_var",
        "power_spectrum/ocean_var",
        "time_mean/rmse/ocean_var",
        "time_mean/bias/ocean_var",
        "time_mean/bias_map/ocean_var",
        "time_mean/gen_map/ocean_var",
        "time_mean_norm/rmse/ocean_var",
        "time_mean_norm/gen_map/ocean_var",
        "time_mean_norm/rmse/ocean_channel_mean",
        "time_mean/ref_bias/ocean_var",
        "time_mean/ref_rmse/ocean_var",
        "time_mean/ref_bias_map/ocean_var",
        "zonal_mean/error/ocean_var",
        "zonal_mean/gen/ocean_var",
        "power_spectrum/positive_norm_bias/ocean_var",
        "power_spectrum/negative_norm_bias/ocean_var",
        "power_spectrum/mean_abs_norm_bias/ocean_var",
        "power_spectrum/smallest_scale_norm_bias/ocean_var",
        "video/ocean_var",
        # atmosphere-specific keys
        "annual/atmos_var",
        "annual/r2/atmos_var_gen",
        "annual/r2/atmos_var_target",
        "annual/rmse/atmos_var",
        "annual/crps/atmos_var",
        "mean_step_20/weighted_rmse/atmos_var",
        "mean_step_20_norm/weighted_rmse/atmos_var",
        "mean_step_20_norm/weighted_rmse/atmosphere_channel_mean",
        "mean_step_20/weighted_bias/atmos_var",
        "mean_step_20/weighted_grad_mag_percent_diff/atmos_var",
        "power_spectrum/atmos_var",
        "time_mean/rmse/atmos_var",
        "time_mean/bias/atmos_var",
        "time_mean/bias_map/atmos_var",
        "time_mean/gen_map/atmos_var",
        "time_mean_norm/rmse/atmos_var",
        "time_mean_norm/gen_map/atmos_var",
        "time_mean_norm/rmse/atmosphere_channel_mean",
        "time_mean/ref_bias/atmos_var",
        "time_mean/ref_rmse/atmos_var",
        "time_mean/ref_bias_map/atmos_var",
        "zonal_mean/error/atmos_var",
        "zonal_mean/gen/atmos_var",
        "power_spectrum/positive_norm_bias/atmos_var",
        "power_spectrum/negative_norm_bias/atmos_var",
        "power_spectrum/mean_abs_norm_bias/atmos_var",
        "power_spectrum/smallest_scale_norm_bias/atmos_var",
        "video/atmos_var",
        # combined key
        "time_mean_norm/rmse/channel_mean",
    ]

    # Check that all expected keys exist in the logs and no extra keys are present
    assert set(summary_logs) == set(expected_keys)
    assert summary.loss == summary_logs["time_mean_norm/rmse/channel_mean"]

    agg.flush_diagnostics()
    ocean_directory = output_dir / "ocean"
    atmosphere_directory = output_dir / "atmosphere"
    expected_file_types = [
        "mean",
        "mean_norm",
        "mean_step_20",
        "zonal_mean",
        "video",
        "time_mean",
        "time_mean_norm",
        "annual",
    ]
    for file_type in expected_file_types:
        ocean_file = ocean_directory / f"{file_type}_diagnostics.nc"
        assert ocean_file.exists()
        atmosphere_file = atmosphere_directory / f"{file_type}_diagnostics.nc"
        assert atmosphere_file.exists()
    ocean_mean_dataset = xr.open_dataset(
        ocean_directory / "mean_diagnostics.nc", decode_timedelta=False
    )
    assert "weighted_bias-ocean_var" in ocean_mean_dataset.data_vars
    assert ocean_mean_dataset["weighted_bias-ocean_var"].size == n_time
    atmosphere_mean_dataset = xr.open_dataset(
        atmosphere_directory / "mean_diagnostics.nc", decode_timedelta=False
    )
    assert "weighted_bias-atmos_var" in atmosphere_mean_dataset.data_vars
    assert atmosphere_mean_dataset["weighted_bias-atmos_var"].size == n_time


def _coupled_ds_info(nx: int, ny: int) -> CoupledDatasetInfo:
    coord = LatLonCoordinates(lon=torch.arange(nx), lat=torch.arange(ny))
    return CoupledDatasetInfo(
        ocean=DatasetInfo(horizontal_coordinates=coord, timestep=TIMESTEP),
        atmosphere=DatasetInfo(horizontal_coordinates=coord, timestep=TIMESTEP),
    )


def _make_one_step_train_output(nx: int, ny: int) -> CoupledTrainOutput:
    batch_size, n_time = 3, 2

    def _component(name: str, loss_key: str) -> TrainOutput:
        return TrainOutput(
            metrics={loss_key: torch.tensor(1.0, device=get_device())},
            target_data=EnsembleTensorDict(
                {name: torch.randn(batch_size, 1, n_time, nx, ny, device=get_device())}
            ),
            gen_data=EnsembleTensorDict(
                {name: torch.randn(batch_size, 1, n_time, nx, ny, device=get_device())}
            ),
            time=xr.DataArray(np.zeros((batch_size, n_time)), dims=["sample", "time"]),
            normalize=lambda x: dict(x),
        )

    return CoupledTrainOutput(
        total_metrics={"loss": torch.tensor(1.0, device=get_device())},
        ocean=_component("ocean_var", "loss/ocean"),
        atmosphere=_component("atmos_var", "loss/atmosphere"),
    )


def _one_step_summary_logs(config: OneStepAggregatorConfig | None) -> dict:
    info = _coupled_ds_info(2, 2)
    agg = OneStepAggregator(
        dataset_info=info,
        save_diagnostics=False,
        config=config,
    )
    agg.record_batch(_make_one_step_train_output(2, 2))
    return agg.get_summary(label="val").logs


def test_one_step_aggregator_default_config_emits_snapshot_for_both():
    # Default (config unspecified) must reproduce today's behavior: snapshot
    # metrics present for both the ocean and atmosphere sub-aggregators.
    logs = _one_step_summary_logs(config=None)
    assert "val/snapshot/image-full-field/ocean_var" in logs
    assert "val/snapshot/image-full-field/atmos_var" in logs


def test_one_step_aggregator_config_reaches_both_sub_aggregators():
    # A non-default config disabling snapshot must reach BOTH sub-aggregators,
    # so no snapshot key survives for either component.
    config = OneStepAggregatorConfig(
        snapshot=OneStepSnapshotMetricConfig(enabled=False)
    )
    logs = _one_step_summary_logs(config=config)
    assert not any(key.startswith("val/snapshot/") for key in logs)
    # sanity check: the disabled keys are exactly the ones present by default
    default_logs = _one_step_summary_logs(config=None)
    assert any(key.startswith("val/snapshot/") for key in default_logs)


def _make_correction_paired_data(
    nx: int,
    ny: int,
    n_time: int,
    ocean_delta: float | None,
    atmosphere_delta: float | None,
    n_sample: int = 2,
) -> CoupledPairedData:
    time = xr.DataArray(
        [
            [
                (cftime.DatetimeProlepticGregorian(2000, 1, 1) + i * TIMESTEP)
                for i in range(n_time)
            ]
            for _ in range(n_sample)
        ],
        dims=["sample", "time"],
    )

    def _realm(name: str, delta: float | None) -> PairedData:
        return PairedData.new_on_device(
            prediction={
                name: torch.randn(n_sample, n_time, ny, nx, device=get_device())
            },
            reference={
                name: torch.randn(n_sample, n_time, ny, nx, device=get_device())
            },
            time=time,
            step_diagnostics=(
                StepDiagnostics(
                    delta={
                        name: torch.full(
                            (n_sample, n_time, ny, nx),
                            delta,
                            device=get_device(),
                        )
                    }
                )
                if delta is not None
                else None
            ),
        )

    return CoupledPairedData(
        ocean_data=_realm("ocean_var", ocean_delta),
        atmosphere_data=_realm("atmos_var", atmosphere_delta),
    )


def _divide_by(std: float):
    def normalize(tensors, apply_mean: bool = True):
        return {k: v / std for k, v in tensors.items()}

    return normalize


def _build_evaluator_aggregator_for_correction(
    ocean_std: float,
    atmosphere_std: float,
    n_time: int,
    config: InferenceEvaluatorAggregatorConfig | None = None,
):
    if config is None:
        config = InferenceEvaluatorAggregatorConfig()
    return config.build(
        dataset_info=_coupled_ds_info(2, 2),
        n_timesteps_ocean=n_time,
        n_timesteps_atmosphere=n_time,
        initial_time=get_zero_time(shape=[2, 0], dims=["sample", "time"]),
        ocean_normalize=_divide_by(ocean_std),
        atmosphere_normalize=_divide_by(atmosphere_std),
        save_diagnostics=False,
    )


def test_inference_evaluator_aggregator_logs_correction_metrics_per_realm():
    n_time = 3
    agg = _build_evaluator_aggregator_for_correction(
        ocean_std=4.0, atmosphere_std=2.0, n_time=n_time
    )
    agg.record_batch(
        _make_correction_paired_data(
            2, 2, n_time, ocean_delta=2.0, atmosphere_delta=-3.0
        )
    )
    summary = agg.get_summary_logs()
    # each realm's delta is normalized with that realm's std
    assert summary["time_mean_norm/correction_magnitude/ocean_var"] == pytest.approx(
        2.0 / 4.0
    )
    assert summary["time_mean_norm/correction_magnitude/atmos_var"] == pytest.approx(
        3.0 / 2.0
    )
    # the signed mean keeps each realm's sign
    assert summary["time_mean_norm/correction_mean/ocean_var"] == pytest.approx(
        2.0 / 4.0
    )
    assert summary["time_mean_norm/correction_mean/atmos_var"] == pytest.approx(
        -3.0 / 2.0
    )


def test_inference_evaluator_aggregator_silent_without_step_diagnostics():
    n_time = 3
    agg = _build_evaluator_aggregator_for_correction(
        ocean_std=4.0, atmosphere_std=2.0, n_time=n_time
    )
    agg.record_batch(
        _make_correction_paired_data(
            2, 2, n_time, ocean_delta=2.0, atmosphere_delta=None
        )
    )
    summary = agg.get_summary_logs()
    assert "time_mean_norm/correction_magnitude/ocean_var" in summary
    assert not any("correction" in key and "atmos_var" in key for key in summary)


def test_inference_evaluator_aggregator_step_diagnostics_config_reaches_both_realms():
    n_time = 3
    config = InferenceEvaluatorAggregatorConfig(
        step_diagnostics=StepDiagnosticsMetricConfig(correction_scalars=False)
    )
    agg = _build_evaluator_aggregator_for_correction(
        ocean_std=4.0, atmosphere_std=2.0, n_time=n_time, config=config
    )
    inference_logs = agg.record_batch(
        _make_correction_paired_data(
            2, 2, n_time, ocean_delta=2.0, atmosphere_delta=3.0
        )
    )
    summary = agg.get_summary_logs()
    all_keys = set(summary) | {key for log in inference_logs for key in log}
    assert not any("correction" in key for key in all_keys)


@pytest.mark.parametrize(
    "ocean_normalize, atmosphere_normalize",
    [
        (None, None),
        (_divide_by(1.0), None),
        (None, _divide_by(1.0)),
    ],
    ids=["neither", "ocean_only", "atmosphere_only"],
)
def test_inference_aggregator_correction_metrics_require_normalizer(
    tmp_path, ocean_normalize, atmosphere_normalize
):
    # default configuration with missing normalizers builds silently
    InferenceAggregatorConfig().build(
        dataset_info=_coupled_ds_info(2, 2),
        n_timesteps_ocean=3,
        n_timesteps_atmosphere=3,
        output_dir=str(tmp_path),
        ocean_normalize=ocean_normalize,
        atmosphere_normalize=atmosphere_normalize,
    )
    # an explicit non-default opt-in with a missing normalizer raises
    config = InferenceAggregatorConfig(
        step_diagnostics=StepDiagnosticsMetricConfig(correction_maps=True)
    )
    with pytest.raises(ValueError, match="normalizer"):
        config.build(
            dataset_info=_coupled_ds_info(2, 2),
            n_timesteps_ocean=3,
            n_timesteps_atmosphere=3,
            output_dir=str(tmp_path),
            ocean_normalize=ocean_normalize,
            atmosphere_normalize=atmosphere_normalize,
        )


def test_inference_aggregator_builds_correction_metrics_with_normalizers(tmp_path):
    n_time = 3
    agg = InferenceAggregatorConfig().build(
        dataset_info=_coupled_ds_info(2, 2),
        n_timesteps_ocean=n_time,
        n_timesteps_atmosphere=n_time,
        output_dir=str(tmp_path),
        ocean_normalize=_divide_by(4.0),
        atmosphere_normalize=_divide_by(2.0),
    )
    agg.record_batch(
        _make_correction_paired_data(
            2, 2, n_time, ocean_delta=2.0, atmosphere_delta=3.0
        )
    )
    summary = agg.get_summary_logs()
    assert summary["time_mean_norm/correction_magnitude/ocean_var"] == pytest.approx(
        2.0 / 4.0
    )
    assert summary["time_mean_norm/correction_magnitude/atmos_var"] == pytest.approx(
        3.0 / 2.0
    )
    agg.flush_diagnostics()
    # each realm's correction diagnostics land in that realm's subdirectory
    assert (tmp_path / "ocean" / "mean_norm_correction_diagnostics.nc").exists()
    assert (tmp_path / "atmosphere" / "mean_norm_correction_diagnostics.nc").exists()


def test_inference_evaluator_aggregator_inline_validation_drops_correction_series():
    # inline validation (fme/coupled/train/train_config.py) builds with
    # enable_time_series=False: correction scalars stay, per-step series drop
    n_time = 3
    agg = InferenceEvaluatorAggregatorConfig().build(
        dataset_info=_coupled_ds_info(2, 2),
        n_timesteps_ocean=n_time,
        n_timesteps_atmosphere=n_time,
        initial_time=get_zero_time(shape=[2, 0], dims=["sample", "time"]),
        ocean_normalize=_divide_by(4.0),
        atmosphere_normalize=_divide_by(2.0),
        save_diagnostics=False,
        enable_time_series=False,
    )
    inference_logs = agg.record_batch(
        _make_correction_paired_data(
            2, 2, n_time, ocean_delta=2.0, atmosphere_delta=3.0
        )
    )
    summary = agg.get_summary_logs()
    assert "time_mean_norm/correction_magnitude/ocean_var" in summary
    assert "time_mean_norm/correction_magnitude/atmos_var" in summary
    assert "time_mean_norm/correction_mean/ocean_var" in summary
    assert "time_mean_norm/correction_mean/atmos_var" in summary
    series_keys = {key for log in inference_logs for key in log}
    assert not any("correction" in key for key in series_keys)
