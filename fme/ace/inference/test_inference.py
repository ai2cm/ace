"""Integration test for inference entrypoint."""

import dataclasses
import datetime
import pathlib

import cftime
import numpy as np
import pytest
import torch
import xarray as xr
import yaml

from fme.ace.aggregator.inference import InferenceAggregatorConfig
from fme.ace.data_loading.batch_data import PrognosticState
from fme.ace.data_loading.inference import (
    ExplicitIndices,
    ForcingDataLoaderConfig,
    InferenceInitialConditionIndices,
    TimestampList,
)
from fme.ace.inference.data_writer import DataWriterConfig
from fme.ace.inference.data_writer.file_writer import FileWriterConfig
from fme.ace.inference.inference import (
    InferenceConfig,
    InitialConditionConfig,
    get_initial_condition,
    main,
)
from fme.ace.inference.test_evaluator import save_stepper_with_ema
from fme.ace.registry import ModuleSelector
from fme.ace.registry.stochastic_sfno import NoiseConditionedSFNOBuilder
from fme.ace.requirements import InitialConditionRequirements
from fme.ace.stepper import StepperConfig
from fme.ace.testing import DimSizes, FV3GFSData, add_ocean_area_statics
from fme.core.area_weights_provider import (
    CHECKPOINT_KEY,
    AreaWeightsProviderABC,
    CosLatAreaWeightsProvider,
    OceanAreaWeightsProvider,
    checkpoint_null_reason,
)
from fme.core.coordinates import (
    DimSize,
    HybridSigmaPressureCoordinate,
    LatLonCoordinates,
)
from fme.core.dataset.data_typing import VariableMetadata
from fme.core.dataset.xarray import XarrayDataConfig
from fme.core.dataset_info import DatasetInfo
from fme.core.logging_utils import LoggingConfig
from fme.core.normalizer import NetworkAndLossNormalizationConfig, NormalizationConfig
from fme.core.ocean import OceanConfig
from fme.core.step.single_module import SingleModuleStepConfig
from fme.core.step.step import StepSelector
from fme.core.testing import mock_wandb
from fme.core.testing.ema import assert_parameters_equal

TIMESTEP = datetime.timedelta(hours=6)


class PlusOne(torch.nn.Module):
    def forward(self, x):
        return x + 1


def save_stepper(
    path: pathlib.Path,
    in_names: list[str],
    out_names: list[str],
    mean: float,
    std: float,
    horizontal_coords: dict[str, xr.DataArray],
    nz_interface: int,
    timestep: datetime.timedelta = TIMESTEP,
    area_weights_provider: AreaWeightsProviderABC | None = None,
):
    all_names = list(set(in_names).union(out_names))
    config = StepperConfig(
        step=StepSelector(
            type="single_module",
            config=dataclasses.asdict(
                SingleModuleStepConfig(
                    builder=ModuleSelector(
                        type="prebuilt", config={"module": PlusOne()}
                    ),
                    in_names=in_names,
                    out_names=out_names,
                    normalization=NetworkAndLossNormalizationConfig(
                        network=NormalizationConfig(
                            means={name: mean for name in all_names},
                            stds={name: std for name in all_names},
                        ),
                    ),
                    ocean=OceanConfig(
                        surface_temperature_name="sst",
                        ocean_fraction_name="ocean_fraction",
                    ),
                ),
            ),
        ),
    )
    horizontal_coordinate = LatLonCoordinates(
        lat=torch.tensor(horizontal_coords["lat"].values, dtype=torch.float32),
        lon=torch.tensor(horizontal_coords["lon"].values, dtype=torch.float32),
    )
    vertical_coordinate = HybridSigmaPressureCoordinate(
        ak=torch.arange(nz_interface), bk=torch.arange(nz_interface)
    )
    dataset_info = DatasetInfo(
        horizontal_coordinates=horizontal_coordinate,
        vertical_coordinate=vertical_coordinate,
        timestep=timestep,
        variable_metadata={
            "prog": VariableMetadata(
                units="m",
                long_name="a prognostic variable",
            ),
        },
        area_weights_provider=area_weights_provider,
    )
    stepper = config.get_stepper(
        dataset_info=dataset_info,
    )
    torch.save({"stepper": stepper.get_state()}, path)


def save_noise_conditioned_stepper(
    path: pathlib.Path,
    in_names: list[str],
    out_names: list[str],
    horizontal_coords: dict[str, xr.DataArray],
    nz_interface: int,
    timestep: datetime.timedelta = TIMESTEP,
):
    """Save a minimal NoiseConditionedSFNO stepper whose noise actually affects
    the output, for testing reproducible stochastic inference.

    ConditionalLayerNorm zero-initializes its noise-conditioning weights, so an
    untrained model would ignore the noise; we fill them with a fixed non-zero
    value (mimicking a trained model) before saving the checkpoint.
    """
    all_names = list(set(in_names).union(out_names))
    config = StepperConfig(
        step=StepSelector(
            type="single_module",
            config=dataclasses.asdict(
                SingleModuleStepConfig(
                    builder=ModuleSelector(
                        type="NoiseConditionedSFNO",
                        config=dataclasses.asdict(
                            NoiseConditionedSFNOBuilder(
                                embed_dim=4,
                                noise_embed_dim=4,
                                noise_type="gaussian",
                                num_layers=2,
                                pos_embed=False,
                                filter_type="linear",
                                filter_num_groups=1,
                            )
                        ),
                    ),
                    in_names=in_names,
                    out_names=out_names,
                    normalization=NetworkAndLossNormalizationConfig(
                        network=NormalizationConfig(
                            means={name: 0.0 for name in all_names},
                            stds={name: 1.0 for name in all_names},
                        ),
                    ),
                    ocean=OceanConfig(
                        surface_temperature_name="sst",
                        ocean_fraction_name="ocean_fraction",
                    ),
                ),
            ),
        ),
    )
    dataset_info = DatasetInfo(
        horizontal_coordinates=LatLonCoordinates(
            lat=torch.tensor(horizontal_coords["lat"].values, dtype=torch.float32),
            lon=torch.tensor(horizontal_coords["lon"].values, dtype=torch.float32),
        ),
        vertical_coordinate=HybridSigmaPressureCoordinate(
            ak=torch.arange(nz_interface), bk=torch.arange(nz_interface)
        ),
        timestep=timestep,
    )
    stepper = config.get_stepper(dataset_info=dataset_info)
    with torch.no_grad():
        for name, param in stepper._step_obj.modules.named_parameters():
            if "W_scale_2d" in name or "W_bias_2d" in name:
                param.fill_(0.1)
    torch.save({"stepper": stepper.get_state()}, path)


def _write_inference_inputs(
    tmp_path: pathlib.Path,
) -> tuple[pathlib.Path, FV3GFSData, pathlib.Path]:
    """Shared data, checkpoint, and initial condition for the seed tests."""
    in_names = ["prog", "sst", "forcing_var", "DSWRFtoa"]
    out_names = ["prog", "sst", "ULWRFtoa", "USWRFtoa"]
    stepper_path = tmp_path / "stepper"
    nz_interface = 4
    data = FV3GFSData(
        path=tmp_path,
        names=["forcing_var", "DSWRFtoa", "sst", "ocean_fraction"],
        dim_sizes=DimSizes(
            n_time=5,
            horizontal=[DimSize("lat", 8), DimSize("lon", 16)],
            nz_interface=4,
        ),
        timestep_days=0.25,
        save_vertical_coordinate=False,
    )
    save_noise_conditioned_stepper(
        stepper_path,
        in_names=in_names,
        out_names=out_names,
        horizontal_coords=data.horizontal_coords,
        nz_interface=nz_interface,
    )
    dims = ["sample", "lat", "lon"]
    initial_condition = xr.Dataset(
        {
            name: xr.DataArray(np.random.rand(1, 8, 16).astype(np.float32), dims=dims)
            for name in ["prog", "sst", "DSWRFtoa"]
        }
    )
    ic_path = tmp_path / "init_data" / "ic.nc"
    ic_path.parent.mkdir()
    initial_condition["time"] = xr.DataArray(
        [cftime.DatetimeProlepticGregorian(2000, 1, 1, 6)],
        dims=["time"],
    )
    initial_condition.to_netcdf(ic_path, mode="w")
    return stepper_path, data, ic_path


def _run_seeded_inference(
    run_dir: pathlib.Path,
    stepper_path: pathlib.Path,
    data: FV3GFSData,
    ic_path: pathlib.Path,
    seed: int | None,
) -> np.ndarray:
    run_dir.mkdir()
    config = InferenceConfig(
        experiment_dir=str(run_dir),
        n_forward_steps=2,
        forward_steps_in_memory=1,
        checkpoint_path=str(stepper_path),
        logging=LoggingConfig(
            log_to_screen=False, log_to_file=False, log_to_wandb=True
        ),
        initial_condition=InitialConditionConfig(path=str(ic_path)),
        forcing_loader=ForcingDataLoaderConfig(
            dataset=data.inference_data_loader_config.dataset,
            num_data_workers=data.inference_data_loader_config.num_data_workers,
        ),
        data_writer=DataWriterConfig(
            save_monthly_files=False,
            save_prediction_files=False,
            files=[FileWriterConfig("autoregressive")],
        ),
        # Drop the global-mean time-series aggregator (pure overhead here); the
        # time_mean/annual/power_spectrum aggregators are always built and cannot
        # be disabled via config.
        aggregator=InferenceAggregatorConfig(log_global_mean_time_series=False),
        seed=seed,
    )
    config_filename = run_dir / "config.yaml"
    with open(config_filename, "w") as f:
        yaml.dump(dataclasses.asdict(config), f)
    with mock_wandb() as wandb:
        wandb.configure(log_to_wandb=True, metrics_log_dir=str(run_dir / "metrics"))
        main(yaml_config=str(config_filename))
    ds = xr.open_dataset(
        run_dir / "autoregressive_predictions.nc", decode_timedelta=False
    )
    return ds["prog"].values


@pytest.mark.slow
def test_inference_entrypoint_seed_reproducible(tmp_path: pathlib.Path):
    """A seeded NoiseConditionedSFNO inference run is reproducible end-to-end,
    and a different seed gives a different result (confirming the noise is
    active, so the reproducibility above is not vacuous). The unseeded default's
    non-reproducibility is covered at the stepper level by
    test_random_state.test_two_seeded_rollouts_match_and_differ_by_seed."""
    stepper_path, data, ic_path = _write_inference_inputs(tmp_path)
    seed0_a = _run_seeded_inference(tmp_path / "s0a", stepper_path, data, ic_path, 0)
    seed0_b = _run_seeded_inference(tmp_path / "s0b", stepper_path, data, ic_path, 0)
    seed1 = _run_seeded_inference(tmp_path / "s1", stepper_path, data, ic_path, 1)

    np.testing.assert_array_equal(seed0_a, seed0_b)
    assert not np.allclose(seed0_a, seed1)


@pytest.mark.parametrize("checkpoint_has_provider", [False, True])
def test_inference_area_weights_come_from_checkpoint(
    tmp_path: pathlib.Path,
    checkpoint_has_provider: bool,
    monkeypatch: pytest.MonkeyPatch,
):
    """Reductions use the checkpoint's area weights; a checkpoint without them
    gets latitude weights even when the forcing store holds areacello and
    sea_surface_fraction."""
    in_names = ["prog", "sst", "forcing_var", "DSWRFtoa"]
    out_names = ["prog", "sst", "ULWRFtoa", "USWRFtoa"]
    nlat, nlon = 8, 16
    rng = np.random.default_rng(0)
    areacello = 1e10 * (0.5 + rng.random((nlat, nlon)))
    sea_surface_fraction = rng.random((nlat, nlon))
    sea_surface_fraction[:, 0] = 0.0
    data = FV3GFSData(
        path=tmp_path,
        names=["forcing_var", "DSWRFtoa", "sst", "ocean_fraction"],
        dim_sizes=DimSizes(
            n_time=4,
            horizontal=[DimSize("lat", nlat), DimSize("lon", nlon)],
            nz_interface=4,
        ),
        timestep_days=0.25,
        save_vertical_coordinate=False,
    )
    if not checkpoint_has_provider:
        add_ocean_area_statics(data.data_filename, areacello, sea_surface_fraction)
    stepper_path = tmp_path / "stepper"
    save_stepper(
        stepper_path,
        in_names=in_names,
        out_names=out_names,
        mean=0.0,
        std=1.0,
        horizontal_coords=data.horizontal_coords,
        nz_interface=4,
        area_weights_provider=(
            OceanAreaWeightsProvider(
                torch.as_tensor(areacello), torch.as_tensor(sea_surface_fraction)
            )
            if checkpoint_has_provider
            else None
        ),
    )
    dims = ["sample", "lat", "lon"]
    initial_condition = xr.Dataset(
        {
            name: xr.DataArray(
                np.random.rand(1, nlat, nlon).astype(np.float32), dims=dims
            )
            for name in ["prog", "sst", "DSWRFtoa"]
        }
    )
    initial_condition["time"] = xr.DataArray(
        [cftime.DatetimeProlepticGregorian(2000, 1, 1, 6)], dims=["time"]
    )
    ic_path = tmp_path / "init_data" / "ic.nc"
    ic_path.parent.mkdir()
    initial_condition.to_netcdf(ic_path, mode="w")
    config = InferenceConfig(
        experiment_dir=str(tmp_path),
        n_forward_steps=2,
        forward_steps_in_memory=1,
        checkpoint_path=str(stepper_path),
        logging=LoggingConfig(
            log_to_screen=False, log_to_file=False, log_to_wandb=True
        ),
        initial_condition=InitialConditionConfig(path=str(ic_path)),
        forcing_loader=ForcingDataLoaderConfig(
            dataset=data.inference_data_loader_config.dataset,
            num_data_workers=0,
        ),
        data_writer=DataWriterConfig(
            save_monthly_files=False,
            save_prediction_files=False,
            files=[FileWriterConfig("autoregressive")],
        ),
    )
    config_filename = tmp_path / "config.yaml"
    with open(config_filename, "w") as f:
        yaml.dump(dataclasses.asdict(config), f)
    logged: list = []
    monkeypatch.setattr(
        "fme.core.dataset_info.log_area_weighting",
        lambda *args: logged.append(args),
    )
    with mock_wandb() as wandb:
        wandb.configure(log_to_wandb=True, metrics_log_dir=str(tmp_path / "metrics"))
        main(yaml_config=str(config_filename))
        first_log = wandb.get_logs()[0]
    [(logged_provider, null_reason, source, realm)] = logged
    assert (source, realm) == ("checkpoint", None)
    assert (logged_provider == CosLatAreaWeightsProvider) != checkpoint_has_provider
    if not checkpoint_has_provider:
        assert null_reason == checkpoint_null_reason({CHECKPOINT_KEY: None})

    if checkpoint_has_provider:
        assert first_log["inference/mean/area_weighting/per_name"] == 1.0
        np.testing.assert_allclose(
            first_log["inference/mean/reduction_area_m2/prog"],
            (areacello * sea_surface_fraction).sum(),
            rtol=1e-5,
        )
    else:
        assert first_log["inference/mean/area_weighting/cos_lat"] == 1.0
        assert "inference/mean/area_weighting/per_name" not in first_log


@pytest.mark.parametrize("n_ensemble_per_ic", [1, 2])
def test_inference_entrypoint(tmp_path: pathlib.Path, n_ensemble_per_ic: int):
    forward_steps_in_memory = 2
    # NOTE: number of inputs and outputs has to be the same for the PlusOne
    # stepper module to work properly
    in_names = ["prog", "sst", "forcing_var", "DSWRFtoa"]
    out_names = ["prog", "sst", "ULWRFtoa", "USWRFtoa"]
    stepper_path = tmp_path / "stepper"
    horizontal = [DimSize("lat", 16), DimSize("lon", 32)]
    nz_interface = 4

    dim_sizes = DimSizes(
        n_time=9,
        horizontal=horizontal,
        nz_interface=4,
    )
    data = FV3GFSData(
        path=tmp_path,
        names=["forcing_var", "DSWRFtoa", "sst", "ocean_fraction"],
        dim_sizes=dim_sizes,
        timestep_days=0.25,
        save_vertical_coordinate=False,
    )
    save_stepper(
        stepper_path,
        in_names=in_names,
        out_names=out_names,
        mean=0.0,
        std=1.0,
        horizontal_coords=data.horizontal_coords,
        nz_interface=nz_interface,
    )
    dims = ["sample", "lat", "lon"]
    initial_condition = xr.Dataset(
        {
            "prog": xr.DataArray(
                np.random.rand(2, 16, 32).astype(np.float32), dims=dims
            ),
            "sst": xr.DataArray(
                np.random.rand(2, 16, 32).astype(np.float32), dims=dims
            ),
            "DSWRFtoa": xr.DataArray(
                np.random.rand(2, 16, 32).astype(np.float32), dims=dims
            ),
        }
    )

    initial_condition_path = tmp_path / "init_data" / "ic.nc"
    initial_condition_path.parent.mkdir()
    initial_condition["time"] = xr.DataArray(
        [
            cftime.DatetimeProlepticGregorian(2000, 1, 1, 6),
            cftime.DatetimeProlepticGregorian(2000, 1, 1, 18),
        ],
        dims=["time"],
    )
    initial_condition.to_netcdf(initial_condition_path, mode="w")
    forcing_loader = ForcingDataLoaderConfig(
        dataset=data.inference_data_loader_config.dataset,
        num_data_workers=data.inference_data_loader_config.num_data_workers,
    )

    config = InferenceConfig(
        experiment_dir=str(tmp_path),
        n_forward_steps=4,
        forward_steps_in_memory=forward_steps_in_memory,
        checkpoint_path=str(stepper_path),
        logging=LoggingConfig(
            log_to_screen=True,
            log_to_file=False,
            log_to_wandb=True,
        ),
        initial_condition=InitialConditionConfig(path=str(initial_condition_path)),
        forcing_loader=forcing_loader,
        data_writer=DataWriterConfig(
            save_monthly_files=False,
            save_prediction_files=False,
            files=[FileWriterConfig("autoregressive")],
        ),
        allow_incompatible_dataset=False,
        n_ensemble_per_ic=n_ensemble_per_ic,
    )
    n_initial_conditions = initial_condition.sizes["sample"]
    config_filename = tmp_path / "config.yaml"
    with open(config_filename, "w") as f:
        yaml.dump(dataclasses.asdict(config), f)

    with mock_wandb() as wandb:
        wandb.configure(log_to_wandb=True, metrics_log_dir=str(tmp_path / "metrics"))
        main(yaml_config=str(config_filename))
        wandb_logs = wandb.get_logs()

    n_ic_timesteps = 1
    summary_log_step = 1
    assert len(wandb_logs) == n_ic_timesteps + config.n_forward_steps + summary_log_step
    for i, log in enumerate(wandb_logs):
        for metric, val in log.items():
            # check that time series metrics match
            if "inference/mean" in metric:
                if i > 0:
                    assert metric in wandb_logs[i]
                    if np.isnan(val):
                        assert np.isnan(wandb_logs[i][metric])
                    else:
                        assert wandb_logs[i][metric] == val
                elif not np.isnan(val):  # for IC only valid data is reported to wandb
                    assert metric in wandb_logs[i]
                    assert wandb_logs[i][metric] == val

    ds = xr.open_dataset(
        tmp_path / "autoregressive_predictions.nc", decode_timedelta=False
    )
    # prognostic in
    assert "prog" in ds
    assert ds["prog"].attrs == {  # this should come from the stepper metadata
        "units": "m",
        "long_name": "a prognostic variable",
    }
    # diags in
    assert "ULWRFtoa" in ds
    assert ds["ULWRFtoa"].attrs == {  # this should come from default metadata
        "units": "W/m**2",
        "long_name": "Upward LW radiative flux at TOA",
    }
    assert "USWRFtoa" in ds

    # derived in
    assert "net_energy_flux_toa_into_atmosphere" in ds
    assert "units" in ds.net_energy_flux_toa_into_atmosphere.attrs
    assert "long_name" in ds.net_energy_flux_toa_into_atmosphere.attrs
    # forcings not in
    assert "DSWRFtoa" not in ds
    assert "forcing_var" not in ds
    n_samples = n_initial_conditions * n_ensemble_per_ic
    assert ds["prog"].sizes == {
        "time": 4,
        "sample": n_samples,
        "lat": 16,
        "lon": 32,
    }
    # the initial condition is tiled across ensemble members (each repeated
    # n_ensemble_per_ic times along the sample dimension)
    expected_ic = np.repeat(initial_condition["prog"].values, n_ensemble_per_ic, axis=0)
    np.testing.assert_allclose(ds["prog"].isel(time=0).values, expected_ic + 1)
    np.testing.assert_allclose(
        ds["prog"].isel(time=1).values, ds["prog"].isel(time=0).values + 1, rtol=1e-6
    )
    saved_data = xr.open_dataset(data.data_filename, decode_timedelta=False)
    ops = LatLonCoordinates(
        lat=torch.as_tensor(saved_data["lat"].values.astype(np.float32)),
        lon=torch.as_tensor(saved_data["lon"].values.astype(np.float32)),
    ).get_gridded_operations()
    # check that inference logs match raw output
    for i in range(1, config.n_forward_steps + 1):
        for log_name in wandb_logs[i]:
            if "inference/mean/weighted_mean_gen" in log_name:
                variable_name = log_name.split("/")[-1]
                # note raw output does not include initial condition, hence
                # i-1 below. Code uses area from data, not stepper above.
                raw_variable = ds[variable_name].isel(time=i - 1)
                raw_global_mean = ops.area_weighted_mean(
                    torch.as_tensor(raw_variable.values)
                ).mean()
                np.testing.assert_allclose(
                    raw_global_mean, wandb_logs[i][log_name], rtol=1e-6
                )
    assert "inference/total_steps_per_second" in wandb_logs[-1]


@pytest.mark.parametrize("n_ensemble", [1, 3])
def test_get_initial_condition(n_ensemble):
    time_da = xr.DataArray([0, 5], dims=["sample"])
    sample = 2
    prognostic_da = xr.DataArray(
        np.random.rand(sample, 16, 32), dims=["sample", "lat", "lon"]
    )
    data = xr.Dataset({"prog": prognostic_da, "time": time_da})
    initial_condition = get_initial_condition(
        data, InitialConditionRequirements(["prog"], n_ensemble=n_ensemble)
    )
    assert isinstance(initial_condition, PrognosticState)
    batch_data = initial_condition.as_batch_data()
    assert batch_data.time.shape == (sample * n_ensemble, 1)
    initial_times = batch_data.time.isel(time=0)
    assert initial_times.shape == (sample * n_ensemble,)
    # broadcast_ensemble uses block ordering (repeat_interleave): each input
    # sample's ensemble members are contiguous, so the time coordinate is the
    # per-sample times repeat-interleaved ([0, 0, 0, 5, 5, 5] for n_ensemble=3),
    # not tiled ([0, 5, 0, 5, 0, 5]). Time must follow the same order as the data.
    np.testing.assert_array_equal(
        initial_times.values, np.repeat(time_da.values, n_ensemble)
    )
    assert batch_data.data["prog"].shape == (sample * n_ensemble, 1, 16, 32)
    for i in range(n_ensemble):
        np.testing.assert_allclose(
            batch_data.data["prog"][i::n_ensemble, ...].squeeze(dim=1).cpu().numpy(),
            data["prog"].values,
        )
    assert batch_data.time.isel(time=0).equals(initial_times)


def test_get_initial_condition_raises_bad_variable_shape():
    # A variable with no spatial dims (only the sample dim) is rejected: the
    # contract is (n_samples, [spatial dims]).
    time_da = xr.DataArray([0, 5], dims=["sample"])
    prognostic_da = xr.DataArray(np.random.rand(2), dims=["sample"])
    data = xr.Dataset({"prog": prognostic_da, "time": time_da})
    with pytest.raises(ValueError, match="spatial dims"):
        get_initial_condition(data, InitialConditionRequirements(["prog"]))


def test_get_initial_condition_healpix_spatial_dims():
    # A HEALPix IC (face/height/width) flows through the lenient path: the
    # horizontal dims are taken from the variable, not assumed to be lat/lon.
    time_da = xr.DataArray([0, 5], dims=["sample"])
    prognostic_da = xr.DataArray(
        np.random.rand(2, 12, 8, 8), dims=["sample", "face", "height", "width"]
    )
    data = xr.Dataset({"prog": prognostic_da, "time": time_da})
    initial_condition = get_initial_condition(
        data, InitialConditionRequirements(["prog"])
    )
    batch_data = initial_condition.as_batch_data()
    assert batch_data.horizontal_dims == ["face", "height", "width"]
    assert batch_data.data["prog"].shape == (2, 1, 12, 8, 8)


def test_get_initial_condition_raises_missing_time():
    prognostic_da = xr.DataArray(
        np.random.rand(2, 16, 32), dims=["sample", "lat", "lon"]
    )
    data = xr.Dataset({"prog": prognostic_da})
    with pytest.raises(ValueError):
        get_initial_condition(data, InitialConditionRequirements(["prog"]))


def test_get_initial_condition_raises_mismatched_time_length():
    time_da = xr.DataArray([0, 5, 10], dims=["time"])
    prognostic_da = xr.DataArray(
        np.random.rand(2, 16, 32), dims=["sample", "lat", "lon"]
    )
    data = xr.Dataset({"prog": prognostic_da, "time": time_da})
    with pytest.raises(ValueError):
        get_initial_condition(data, InitialConditionRequirements(["prog"]))


@pytest.mark.parametrize(
    "start_indices, expected_time_values",
    [
        (
            None,
            [
                cftime.datetime(2000, 1, 1, 6),
                cftime.datetime(2000, 1, 1, 12),
                cftime.datetime(2000, 1, 1, 18),
            ],
        ),
        (
            InferenceInitialConditionIndices(
                n_initial_conditions=2, first=0, interval=2
            ),
            [cftime.datetime(2000, 1, 1, 6), cftime.datetime(2000, 1, 1, 18)],
        ),
        (
            ExplicitIndices([0, 2]),
            [cftime.datetime(2000, 1, 1, 6), cftime.datetime(2000, 1, 1, 18)],
        ),
        (
            TimestampList(times=["2000-01-01T06:00:00", "2000-01-01T18:00:00"]),
            [cftime.datetime(2000, 1, 1, 6), cftime.datetime(2000, 1, 1, 18)],
        ),
        (
            ExplicitIndices([1]),
            [
                cftime.datetime(2000, 1, 1, 12),
            ],
        ),
    ],
)
def test__subselect_initial_conditions(tmp_path, start_indices, expected_time_values):
    initial_condition = xr.Dataset(
        {"prog": xr.DataArray(np.random.rand(3, 16, 32), dims=["sample", "lat", "lon"])}
    )
    initial_condition_path = tmp_path / "init_data" / "ic.nc"
    initial_condition_path.parent.mkdir()
    initial_condition["time"] = xr.DataArray(
        [
            cftime.datetime(2000, 1, 1, 6),
            cftime.datetime(2000, 1, 1, 12),
            cftime.datetime(2000, 1, 1, 18),
        ],
        dims=["sample"],
    )
    initial_condition.to_netcdf(initial_condition_path, mode="w")

    ic_config = InitialConditionConfig(
        path=str(initial_condition_path),
        start_indices=start_indices,
    )
    ic_data = ic_config.get_dataset()

    np.testing.assert_array_equal(ic_data.time.values, np.array(expected_time_values))
    assert ic_data["prog"].shape == (len(expected_time_values), 16, 32)


@pytest.mark.parametrize(
    "use_ema_if_available, expect_ema",
    [(None, True), (True, True), (False, False)],
    ids=["default", "enabled", "disabled"],
)
def test_inference_config_load_stepper_uses_ema_weights(
    tmp_path: pathlib.Path, use_ema_if_available: bool | None, expect_ema: bool
):
    checkpoint_path = tmp_path / "ckpt.tar"
    stepper_weights, ema_weights = save_stepper_with_ema(checkpoint_path)
    config = InferenceConfig(
        experiment_dir=str(tmp_path),
        n_forward_steps=1,
        checkpoint_path=str(checkpoint_path),
        logging=LoggingConfig(),
        initial_condition=InitialConditionConfig(path="unused"),
        forcing_loader=ForcingDataLoaderConfig(
            dataset=XarrayDataConfig(data_path="unused")
        ),
    )
    if use_ema_if_available is not None:
        config = dataclasses.replace(config, use_ema_if_available=use_ema_if_available)

    stepper = config.load_stepper()

    assert_parameters_equal(
        stepper.modules, ema_weights if expect_ema else stepper_weights
    )
