import dataclasses
import inspect
import os
import pathlib
import shutil
from collections.abc import Callable
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
import xarray as xr
import yaml

from fme.ace.inference.data_writer.main import DataWriterConfig
from fme.ace.stepper import StepperOverrideConfig
from fme.ace.stepper import load_stepper as load_single_stepper
from fme.ace.stepper.derived_forcings import DerivedForcingsConfig
from fme.ace.testing import add_ocean_area_statics
from fme.core.area_weights_provider import (
    CHECKPOINT_KEY,
    CosLatAreaWeightsProvider,
    OceanAreaWeightsProvider,
    checkpoint_null_reason,
)
from fme.core.corrector.atmosphere import AtmosphereCorrectorConfig
from fme.core.dataset.xarray import XarrayDataConfig
from fme.core.logging_utils import LoggingConfig
from fme.core.registry.corrector import CorrectorSelector
from fme.core.registry.module import ModuleSelector
from fme.core.testing import mock_wandb
from fme.core.testing.ema import (
    ScaledIdentity,
    assert_parameters_equal,
    save_checkpoint_with_ema,
)
from fme.coupled.data_loading.config import CoupledDatasetWithOptionalOceanConfig
from fme.coupled.data_loading.inference import (
    InferenceDataLoaderConfig,
    InferenceInitialConditionIndices,
)
from fme.coupled.data_loading.test_data_loader import (
    MockCoupledData,
    create_coupled_data_on_disk,
)
from fme.coupled.dataset_info import CoupledDatasetInfo
from fme.coupled.inference.data_writer import CoupledDataWriterConfig
from fme.coupled.inference.evaluator import (
    InferenceEvaluatorConfig,
    StandaloneComponentCheckpointsConfig,
    StandaloneComponentConfig,
    apply_coupled_stepper_config_inference_overrides,
    load_stepper,
    load_stepper_config,
    main,
)
from fme.coupled.stepper import (
    CoupledStepper,
    CoupledStepperConfig,
    load_coupled_stepper,
)
from fme.coupled.test_stepper import (
    AddOneWithNoise,
    CoupledDatasetInfoBuilder,
    get_stepper_config,
)

DIR = pathlib.Path(__file__).parent


def test_standalone_checkpoints_config_init_args():
    ignore_args = [
        "parameter_init",
        "ocean_stepper_override",
        "atmosphere_stepper_override",
    ]
    stepper_config_init_args = set(
        inspect.signature(CoupledStepperConfig.__init__).parameters.keys()
    ).difference(ignore_args)
    init_args = set(
        inspect.signature(
            StandaloneComponentCheckpointsConfig.__init__
        ).parameters.keys()
    ).difference(ignore_args)
    assert init_args == stepper_config_init_args, (
        "StandaloneComponentCheckpointsConfig should have the same init args as "
        "CoupledStepperConfig. Were new args added?"
    )


def test_load_stepper_config_ocean_prescribed_override_updates_forcing_window(
    tmp_path: pathlib.Path,
):
    """
    Coupled ckpt without prescribed names + override refreshes ocean forcing window.
    """
    ocean_in_names = ["o_exog", "exog", "sst", "a_diag", "sfc_temp", "thetao_18"]
    ocean_out_names = ["sst", "thetao_18"]
    atmos_in_names = ["exog", "ocean_fraction", "sfc_temp"]
    atmos_out_names = ["a_diag", "sfc_temp"]
    stepper_data_dir = tmp_path / "stepper_data"
    dataset_info, _ = _create_dataset_info_for_stepper(
        ocean_in_names=ocean_in_names,
        ocean_out_names=ocean_out_names,
        atmos_in_names=atmos_in_names,
        atmos_out_names=atmos_out_names,
        n_coupled_steps=2,
        n_initial_conditions=1,
        data_dir=stepper_data_dir,
    )
    ckpt = save_coupled_stepper(
        tmp_path,
        ocean_in_names=ocean_in_names,
        ocean_out_names=ocean_out_names,
        atmos_in_names=atmos_in_names,
        atmos_out_names=atmos_out_names,
        dataset_info=dataset_info,
        sfc_temp_name_in_atmosphere_data="sfc_temp",
        ocean_fraction_name="ocean_fraction",
    )
    assert isinstance(ckpt, str)

    cfg_default = load_stepper_config(ckpt)
    assert "thetao_18" not in cfg_default.ocean_forcing_window_names

    override = StepperOverrideConfig(prescribed_prognostic_names=["thetao_18"])
    cfg_override = load_stepper_config(ckpt, ocean_stepper_override=override)
    assert "thetao_18" in cfg_override.ocean_forcing_window_names
    ocean_reqs = cfg_override.get_forcing_window_data_requirements(1).ocean_requirements
    assert "thetao_18" in ocean_reqs.names


def seed_negative_values(data_path: str, name: str) -> None:
    """Overwrite a variable on disk with the negation of its values (the mock
    data is uniform in [0, 1), so the result is negative on-mask; NaN-masked
    points stay NaN). A ``force_positive`` clamp only bites where the value is
    already negative, so this makes such a corrector produce a nonzero delta.
    """
    with xr.open_dataset(data_path, decode_times=False, decode_timedelta=False) as ds:
        ds = ds.load()
    ds[name] = -ds[name]
    ds.to_netcdf(data_path)


def save_coupled_stepper(
    base_dir: pathlib.Path,
    ocean_in_names: list[str],
    ocean_out_names: list[str],
    atmos_in_names: list[str],
    atmos_out_names: list[str],
    dataset_info: CoupledDatasetInfo,
    sst_name_in_ocean_data: str = "sst",
    sfc_temp_name_in_atmosphere_data: str = "surface_temperature",
    ocean_fraction_name: str = "ocean_fraction",
    save_standalone_component_checkpoints: bool = False,
    ocean_timedelta: str = "2D",
    atmosphere_timedelta: str = "1D",
    ocean_builder: ModuleSelector | None = None,
    atmosphere_builder: ModuleSelector | None = None,
    ocean_corrector: CorrectorSelector | None = None,
    atmosphere_corrector: CorrectorSelector | None = None,
) -> str | StandaloneComponentCheckpointsConfig:
    config = get_stepper_config(
        ocean_in_names=ocean_in_names,
        ocean_out_names=ocean_out_names,
        atmosphere_in_names=atmos_in_names,
        atmosphere_out_names=atmos_out_names,
        sst_name_in_ocean_data=sst_name_in_ocean_data,
        sfc_temp_name_in_atmosphere_data=sfc_temp_name_in_atmosphere_data,
        ocean_fraction_name=ocean_fraction_name,
        ocean_timedelta=ocean_timedelta,
        atmosphere_timedelta=atmosphere_timedelta,
        ocean_builder=ocean_builder,
        atmosphere_builder=atmosphere_builder,
        ocean_corrector=ocean_corrector,
        atmosphere_corrector=atmosphere_corrector,
    )
    if save_standalone_component_checkpoints:
        ocean_stepper = config.ocean.stepper.get_stepper(dataset_info.ocean)
        atmos_stepper = config.atmosphere.stepper.get_stepper(dataset_info.atmosphere)
        ocean_path = base_dir / "ocean.pt"
        atmos_path = base_dir / "atmos.pt"
        torch.save({"stepper": ocean_stepper.get_state()}, ocean_path)
        torch.save({"stepper": atmos_stepper.get_state()}, atmos_path)
        return StandaloneComponentCheckpointsConfig(
            ocean=StandaloneComponentConfig(
                timedelta=ocean_timedelta,
                path=str(ocean_path),
            ),
            atmosphere=StandaloneComponentConfig(
                timedelta=atmosphere_timedelta,
                path=str(atmos_path),
            ),
            sst_name=sst_name_in_ocean_data,
        )
    coupled_stepper = config.get_stepper(dataset_info)
    coupled_path = base_dir / "coupled.pt"
    torch.save({"stepper": coupled_stepper.get_state()}, coupled_path)
    return str(coupled_path)


def inference_helper(
    tmp_path: pathlib.Path,
    ocean_in_names: list[str],
    ocean_out_names: list[str],
    atmos_in_names: list[str],
    atmos_out_names: list[str],
    n_coupled_steps: int,
    coupled_steps_in_memory: int,
    n_initial_conditions: int,
    checkpoint_path: str | StandaloneComponentCheckpointsConfig,
    use_prediction_data: bool = False,
    expected_derived_names: list[str] | None = None,
    mock_data: MockCoupledData | None = None,
):
    """
    Reusable helper for running coupled inference tests.

    Creates mock data, runs inference using the provided checkpoint, and
    performs assertions on the output.

    Args:
        mock_data: If provided, reuse this data for inference instead of
            creating new mock data. This ensures the inference data shares the
            same mask as the stepper checkpoint, which is necessary for derived
            variable metrics to be non-NaN.

    Note: Mock data is created with a 2:1 ratio of atmosphere to ocean timesteps,
    resulting in ocean_timedelta="2D" and atmosphere_timedelta="1D".
    """
    if expected_derived_names is None:
        expected_derived_names = []

    if mock_data is None:
        all_ocean_names = set(ocean_in_names + ocean_out_names)
        all_atmos_names = set(atmos_in_names + atmos_out_names)

        # variables with larger ocean timestep
        ocean_names = list(all_ocean_names - set(atmos_out_names))
        # variables with smaller atmosphere timestep
        atmos_names = list(all_atmos_names - set(ocean_out_names))

        data_dir = tmp_path / "data"
        data_dir.mkdir()
        # create_coupled_data_on_disk already accounts for one initial condition
        n_extra_initial_conditions = n_initial_conditions - 1
        n_forward_times_ocean = n_coupled_steps + n_extra_initial_conditions
        n_forward_times_atmos = n_forward_times_ocean * 2
        mock_data = create_coupled_data_on_disk(
            data_dir,
            n_forward_times_ocean=n_forward_times_ocean,
            n_forward_times_atmosphere=n_forward_times_atmos,
            ocean_names=ocean_names,
            atmosphere_names=atmos_names,
            atmosphere_start_time_offset_from_ocean=1,
            n_levels_ocean=1,
            n_levels_atmosphere=1,
        )
    inference_data_config = InferenceDataLoaderConfig(
        dataset=CoupledDatasetWithOptionalOceanConfig(
            ocean=XarrayDataConfig(data_path=mock_data.ocean.data_dir),
            atmosphere=XarrayDataConfig(
                data_path=mock_data.atmosphere.data_dir,
            ),
        ),
        start_indices=InferenceInitialConditionIndices(
            first=0, n_initial_conditions=n_initial_conditions, interval=1
        ),
    )
    if use_prediction_data:
        prediction_data = inference_data_config
    else:
        prediction_data = None
    config = InferenceEvaluatorConfig(
        experiment_dir=str(tmp_path),
        n_coupled_steps=n_coupled_steps,
        checkpoint_path=checkpoint_path,
        logging=LoggingConfig(log_to_screen=True, log_to_file=False, log_to_wandb=True),
        loader=inference_data_config,
        prediction_loader=prediction_data,
        data_writer=CoupledDataWriterConfig(
            ocean=DataWriterConfig(
                save_prediction_files=True,
                save_monthly_files=True,
            ),
            atmosphere=DataWriterConfig(
                save_prediction_files=True,
                save_monthly_files=True,
            ),
        ),
        coupled_steps_in_memory=coupled_steps_in_memory,
    )
    config_filename = tmp_path / "config.yaml"
    with open(config_filename, "w") as f:
        yaml.dump(dataclasses.asdict(config), f)

    with mock_wandb() as wandb:
        wandb.configure(log_to_wandb=True, metrics_log_dir=str(tmp_path / "metrics"))
        main(yaml_config=str(config_filename))
        wandb_logs = wandb.get_logs()

    # n_coupled_steps + initial_condition + summaries
    assert len(wandb_logs) == n_coupled_steps * 2 + 2

    ocean_output_path = tmp_path / "ocean" / "autoregressive_predictions.nc"
    atmos_output_path = tmp_path / "atmosphere" / "autoregressive_predictions.nc"
    ds_ocean = xr.open_dataset(ocean_output_path, decode_timedelta=False)
    ds_atmos = xr.open_dataset(atmos_output_path, decode_timedelta=False)

    # vertical coordinates are not written out
    assert "lat" in ds_ocean.coords
    assert "lon" in ds_ocean.coords
    assert "lat" in ds_atmos.coords
    assert "lon" in ds_atmos.coords
    assert (
        "idepth_0" not in ds_ocean.coords
    ), "TODO: update this assertion now that vertical coords are written"
    assert "idepth_0" not in ds_atmos.coords
    assert (
        "ak_0" not in ds_atmos.coords
    ), "TODO: update this assertion now that vertical coords are written"
    assert "ak_0" not in ds_ocean.coords

    all_out_names = ocean_out_names + atmos_out_names + expected_derived_names
    ds_out_names = set(ds_ocean.data_vars).union(ds_atmos.data_vars)

    for name in expected_derived_names:
        assert name in ds_out_names

    if use_prediction_data:
        assert not os.path.exists(tmp_path / "atmosphere/restart.nc")
        assert not os.path.exists(tmp_path / "atmosphere/initial_condition.nc")
        assert not os.path.exists(tmp_path / "ocean/restart.nc")
        assert not os.path.exists(tmp_path / "ocean/initial_condition.nc")
        for var in all_out_names:
            rmse_key = f"inference/mean/weighted_rmse/{var}"
            bias_key = f"inference/mean/weighted_bias/{var}"
            logs_with_rmse = [log for log in wandb_logs if rmse_key in log]
            logs_with_bias = [log for log in wandb_logs if bias_key in log]
            for log in logs_with_rmse:
                assert log[rmse_key] == 0.0
            for log in logs_with_bias:
                assert log[bias_key] == 0.0
        for var in expected_derived_names:
            rmse_key = f"inference/mean/weighted_rmse/{var}"
            logs_with_rmse = [log for log in wandb_logs if rmse_key in log]
            assert len(logs_with_rmse) > 0, f"No RMSE logged for {var}"
    return wandb_logs


def _create_dataset_info_for_stepper(
    ocean_in_names: list[str],
    ocean_out_names: list[str],
    atmos_in_names: list[str],
    atmos_out_names: list[str],
    n_coupled_steps: int,
    n_initial_conditions: int,
    data_dir: pathlib.Path,
):
    """
    Create mock data and return dataset_info needed for stepper creation.

    Uses the same parameters as inference_helper to ensure compatibility.
    """
    all_ocean_names = set(ocean_in_names + ocean_out_names)
    all_atmos_names = set(atmos_in_names + atmos_out_names)

    # variables with larger ocean timestep
    ocean_names = list(all_ocean_names - set(atmos_out_names))
    # variables with smaller atmosphere timestep
    atmos_names = list(all_atmos_names - set(ocean_out_names))

    data_dir.mkdir(exist_ok=True)
    n_extra_initial_conditions = n_initial_conditions - 1
    n_forward_times_ocean = n_coupled_steps + n_extra_initial_conditions
    n_forward_times_atmos = n_forward_times_ocean * 2
    mock_data = create_coupled_data_on_disk(
        data_dir,
        n_forward_times_ocean=n_forward_times_ocean,
        n_forward_times_atmosphere=n_forward_times_atmos,
        ocean_names=ocean_names,
        atmosphere_names=atmos_names,
        atmosphere_start_time_offset_from_ocean=True,
        n_levels_ocean=1,
        n_levels_atmosphere=1,
    )
    dataset_info = CoupledDatasetInfoBuilder(
        vcoord=mock_data.vcoord,
        hcoord=mock_data.hcoord,
        ocean_timestep=mock_data.ocean.timestep,
        atmos_timestep=mock_data.atmosphere.timestep,
        ocean_spatial_mask_provider=mock_data.ocean.spatial_mask_provider,
        atmos_spatial_mask_provider=mock_data.atmosphere.spatial_mask_provider,
    ).dataset_info
    return dataset_info, mock_data


def test_evaluator_n_coupled_steps_divisible_by_coupled_steps_in_memory():
    with pytest.raises(
        ValueError,
        match="n_coupled_steps must be divisible by coupled_steps_in_memory",
    ):
        InferenceEvaluatorConfig(
            experiment_dir="test",
            n_coupled_steps=3,
            checkpoint_path="test.pt",
            logging=MagicMock(),
            loader=MagicMock(),
            coupled_steps_in_memory=2,
        )


@pytest.mark.parametrize(
    "override",
    [
        StepperOverrideConfig(ocean=None),
        StepperOverrideConfig(derived_forcings=DerivedForcingsConfig()),
    ],
)
def test_apply_coupled_overrides_rejects_non_prescribed_override(override):
    config = get_stepper_config(
        ocean_in_names=["o_exog", "exog", "sst", "a_diag", "sfc_temp"],
        ocean_out_names=["sst"],
        atmosphere_in_names=["exog", "ocean_frac", "sfc_temp"],
        atmosphere_out_names=["a_diag", "sfc_temp"],
        sst_name_in_ocean_data="sst",
        sfc_temp_name_in_atmosphere_data="sfc_temp",
        ocean_fraction_name="ocean_frac",
    )
    with pytest.raises(ValueError, match="only support prescribed_prognostic_names"):
        apply_coupled_stepper_config_inference_overrides(
            config, ocean_override=override, atmosphere_override=None
        )


def test_apply_coupled_overrides_accepts_corrector():
    config = get_stepper_config(
        ocean_in_names=["o_exog", "exog", "sst", "a_diag", "sfc_temp"],
        ocean_out_names=["sst"],
        atmosphere_in_names=["exog", "ocean_frac", "sfc_temp"],
        atmosphere_out_names=["a_diag", "sfc_temp"],
        sst_name_in_ocean_data="sst",
        sfc_temp_name_in_atmosphere_data="sfc_temp",
        ocean_fraction_name="ocean_frac",
        atmosphere_corrector=AtmosphereCorrectorConfig(
            force_positive_names=["sfc_temp"]
        ),
    )
    atmosphere_corrector = config.atmosphere.stepper.step.config["corrector"]
    assert atmosphere_corrector["force_positive_names"] == ["sfc_temp"]
    ocean_forcing_names_before = set(config.ocean_forcing_window_names)

    apply_coupled_stepper_config_inference_overrides(
        config,
        ocean_override=None,
        atmosphere_override=StepperOverrideConfig(
            corrector=CorrectorSelector(type="atmosphere_corrector", config={})
        ),
    )
    atmosphere_corrector = config.atmosphere.stepper.step.config["corrector"]
    assert atmosphere_corrector == {
        "type": "atmosphere_corrector",
        "config": {},
        "corrector_disabled_epochs": 0,
    }
    assert set(config.ocean_forcing_window_names) == ocean_forcing_names_before


def test_apply_coupled_overrides_rejects_ocean_supplied_prescribed_collision():
    """An override prescribing an atmosphere name the ocean supplies must fail
    when the override is applied, not at the first coupled step."""
    config = get_stepper_config(
        ocean_in_names=["o_exog", "exog", "sst", "a_diag", "sfc_temp"],
        ocean_out_names=["sst"],
        atmosphere_in_names=["exog", "ocean_frac", "sfc_temp"],
        atmosphere_out_names=["a_diag", "sfc_temp"],
        sst_name_in_ocean_data="sst",
        sfc_temp_name_in_atmosphere_data="sfc_temp",
        ocean_fraction_name="ocean_frac",
    )
    override = StepperOverrideConfig(prescribed_prognostic_names=["sfc_temp"])
    with pytest.raises(ValueError, match="overlap ocean-supplied"):
        apply_coupled_stepper_config_inference_overrides(
            config, ocean_override=None, atmosphere_override=override
        )


def test_evaluator_rejects_top_level_override_with_standalone_checkpoint():
    standalone = StandaloneComponentCheckpointsConfig(
        ocean=StandaloneComponentConfig(timedelta="2D", path="ocean.pt"),
        atmosphere=StandaloneComponentConfig(timedelta="1D", path="atmos.pt"),
    )
    with pytest.raises(ValueError, match="single coupled checkpoint"):
        InferenceEvaluatorConfig(
            experiment_dir="test",
            n_coupled_steps=2,
            checkpoint_path=standalone,
            logging=MagicMock(),
            loader=MagicMock(),
            ocean_stepper_override=StepperOverrideConfig(
                prescribed_prognostic_names=["thetao_18"]
            ),
        )


@pytest.mark.parametrize(
    "n_coupled_steps,coupled_steps_in_memory,n_initial_conditions,"
    "save_standalone_component_checkpoints,use_prediction_data",
    [
        (2, 1, 2, True, False),
        (4, 2, 1, False, False),
        (2, 2, 1, False, False),
        (2, 1, 2, False, True),
    ],
)
@pytest.mark.medium_duration
def test_evaluator_inference(
    tmp_path: pathlib.Path,
    n_coupled_steps: int,
    coupled_steps_in_memory: int,
    n_initial_conditions: int,
    save_standalone_component_checkpoints: bool,
    use_prediction_data: bool,
):
    ocean_in_names = ["o_prog", "sst", "mask_0", "a_diag", "thetao_0"]
    ocean_out_names = ["o_prog", "sst", "o_diag", "thetao_0"]
    atmos_in_names = ["a_prog", "surface_temperature", "ocean_fraction"]
    atmos_out_names = ["a_prog", "surface_temperature", "a_diag"]
    expected_derived_names = ["ocean_heat_content"]

    # Create mock data for stepper creation
    stepper_data_dir = tmp_path / "stepper_data"
    dataset_info, mock_data = _create_dataset_info_for_stepper(
        ocean_in_names=ocean_in_names,
        ocean_out_names=ocean_out_names,
        atmos_in_names=atmos_in_names,
        atmos_out_names=atmos_out_names,
        n_coupled_steps=n_coupled_steps,
        n_initial_conditions=n_initial_conditions,
        data_dir=stepper_data_dir,
    )
    checkpoint_path = save_coupled_stepper(
        tmp_path,
        ocean_in_names=ocean_in_names,
        ocean_out_names=ocean_out_names,
        atmos_in_names=atmos_in_names,
        atmos_out_names=atmos_out_names,
        dataset_info=dataset_info,
        save_standalone_component_checkpoints=save_standalone_component_checkpoints,
        ocean_timedelta=mock_data.ocean.timedelta,
        atmosphere_timedelta=mock_data.atmosphere.timedelta,
    )

    # Run inference using the helper, reusing stepper mock data so the
    # inference data shares the same mask as the checkpoint's depth coordinate.
    inference_helper(
        tmp_path=tmp_path,
        ocean_in_names=ocean_in_names,
        ocean_out_names=ocean_out_names,
        atmos_in_names=atmos_in_names,
        atmos_out_names=atmos_out_names,
        n_coupled_steps=n_coupled_steps,
        coupled_steps_in_memory=coupled_steps_in_memory,
        n_initial_conditions=n_initial_conditions,
        checkpoint_path=checkpoint_path,
        use_prediction_data=use_prediction_data,
        expected_derived_names=expected_derived_names,
        mock_data=mock_data,
    )


def ocean_area_statics(
    shape: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray, OceanAreaWeightsProvider]:
    """areacello, sea_surface_fraction (zero in the first longitude column)
    and the provider built from them."""
    rng = np.random.default_rng(0)
    areacello = 1e10 * (0.5 + rng.random(shape))
    sea_surface_fraction = rng.random(shape)
    sea_surface_fraction[:, 0] = 0.0
    provider = OceanAreaWeightsProvider(
        torch.as_tensor(areacello), torch.as_tensor(sea_surface_fraction)
    )
    return areacello, sea_surface_fraction, provider


@pytest.mark.parametrize("checkpoint_has_provider", [False, True])
def test_evaluator_area_weights_come_from_checkpoint(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    checkpoint_has_provider: bool,
):
    """Aggregators use the checkpoint's ocean area weights; a checkpoint
    without them gets latitude weights even when the ocean store holds
    areacello and sea_surface_fraction."""
    ocean_in_names = ["o_prog", "sst", "mask_0", "a_diag"]
    ocean_out_names = ["o_prog", "sst", "o_diag"]
    atmos_in_names = ["a_prog", "surface_temperature", "ocean_fraction"]
    atmos_out_names = ["a_prog", "surface_temperature", "a_diag"]
    dataset_info, mock_data = _create_dataset_info_for_stepper(
        ocean_in_names=ocean_in_names,
        ocean_out_names=ocean_out_names,
        atmos_in_names=atmos_in_names,
        atmos_out_names=atmos_out_names,
        n_coupled_steps=1,
        n_initial_conditions=1,
        data_dir=tmp_path / "stepper_data",
    )
    areacello, sea_surface_fraction, provider = ocean_area_statics(
        tuple(mock_data.img_shape)
    )
    if checkpoint_has_provider:
        dataset_info = CoupledDatasetInfo(
            ocean=dataset_info.ocean.with_area_weights_provider(provider),
            atmosphere=dataset_info.atmosphere,
        )
    else:
        add_ocean_area_statics(
            os.path.join(mock_data.ocean.data_dir, "data.nc"),
            areacello,
            sea_surface_fraction,
        )
    checkpoint_path = save_coupled_stepper(
        tmp_path,
        ocean_in_names=ocean_in_names,
        ocean_out_names=ocean_out_names,
        atmos_in_names=atmos_in_names,
        atmos_out_names=atmos_out_names,
        dataset_info=dataset_info,
        ocean_timedelta=mock_data.ocean.timedelta,
        atmosphere_timedelta=mock_data.atmosphere.timedelta,
    )
    logged: dict[str | None, list] = {}
    monkeypatch.setattr(
        "fme.core.dataset_info.log_area_weighting",
        lambda provider, null_reason, source, realm=None: logged.setdefault(
            realm, []
        ).append((provider, null_reason, source)),
    )
    inference_helper(
        tmp_path=tmp_path,
        ocean_in_names=ocean_in_names,
        ocean_out_names=ocean_out_names,
        atmos_in_names=atmos_in_names,
        atmos_out_names=atmos_out_names,
        n_coupled_steps=1,
        coupled_steps_in_memory=1,
        n_initial_conditions=1,
        checkpoint_path=checkpoint_path,
        mock_data=mock_data,
    )
    assert set(logged) == {"atmosphere", "ocean"}
    assert len(logged["atmosphere"]) == 1
    [(ocean_provider, ocean_null_reason, source)] = logged["ocean"]
    assert source == "checkpoint"
    if checkpoint_has_provider:
        assert ocean_provider == provider
    else:
        assert ocean_provider == CosLatAreaWeightsProvider
        assert ocean_null_reason == checkpoint_null_reason({CHECKPOINT_KEY: None})


def test_inference_backwards_compatibility(tmp_path: pathlib.Path):
    """
    Inference test using a serialized model from an earlier commit, to ensure
    earlier models can be used with the updated inference code.
    """
    ocean_in_names = ["o_prog", "sst", "mask_0", "a_diag"]
    ocean_out_names = ["o_prog", "sst", "o_diag"]
    atmos_in_names = ["a_prog", "surface_temperature", "ocean_fraction"]
    atmos_out_names = ["a_prog", "surface_temperature", "a_diag"]

    stepper_path = DIR / "coupled_stepper_test_data"
    n_coupled_steps = 2
    n_initial_conditions = 1

    mock_data: MockCoupledData | None = None
    if not stepper_path.exists():
        # This helps us to re-generate data if the stepper changes.
        # To re-generate, just delete the data and run the test (it will fail).
        stepper_data_dir = tmp_path / "stepper_data"
        dataset_info, mock_data = _create_dataset_info_for_stepper(
            ocean_in_names=ocean_in_names,
            ocean_out_names=ocean_out_names,
            atmos_in_names=atmos_in_names,
            atmos_out_names=atmos_out_names,
            n_coupled_steps=n_coupled_steps,
            n_initial_conditions=n_initial_conditions,
            data_dir=stepper_data_dir,
        )
        assert mock_data is not None
        checkpoint_path = save_coupled_stepper(
            tmp_path,
            ocean_in_names=ocean_in_names,
            ocean_out_names=ocean_out_names,
            atmos_in_names=atmos_in_names,
            atmos_out_names=atmos_out_names,
            dataset_info=dataset_info,
            save_standalone_component_checkpoints=False,
            ocean_timedelta=mock_data.ocean.timedelta,
            atmosphere_timedelta=mock_data.atmosphere.timedelta,
        )
        assert isinstance(checkpoint_path, str)
        shutil.copy(checkpoint_path, stepper_path)
        assert False, "coupled_stepper_test_data did not exist, it has been created"

    inference_helper(
        tmp_path=tmp_path,
        ocean_in_names=ocean_in_names,
        ocean_out_names=ocean_out_names,
        atmos_in_names=atmos_in_names,
        atmos_out_names=atmos_out_names,
        n_coupled_steps=n_coupled_steps,
        coupled_steps_in_memory=1,
        n_initial_conditions=n_initial_conditions,
        checkpoint_path=str(stepper_path),
        mock_data=mock_data,
    )


# names shared by the seeded-reproducibility helpers below
_SEED_OCEAN_IN_NAMES = ["o_prog", "sst", "mask_0", "a_diag"]
_SEED_OCEAN_OUT_NAMES = ["o_prog", "sst", "o_diag"]
_SEED_ATMOS_IN_NAMES = ["a_prog", "surface_temperature", "ocean_fraction"]
_SEED_ATMOS_OUT_NAMES = ["a_prog", "surface_temperature", "a_diag"]
_SEED_N_COUPLED_STEPS = 2


def _save_stochastic_coupled_stepper(
    tmp_path: pathlib.Path,
) -> tuple[str, MockCoupledData]:
    """A coupled checkpoint whose atmosphere draws noise, and its mock data.

    The noise is what makes the seed observable in the output. The ocean stays
    deterministic, as in the coupled configurations run today.
    """
    dataset_info, mock_data = _create_dataset_info_for_stepper(
        ocean_in_names=_SEED_OCEAN_IN_NAMES,
        ocean_out_names=_SEED_OCEAN_OUT_NAMES,
        atmos_in_names=_SEED_ATMOS_IN_NAMES,
        atmos_out_names=_SEED_ATMOS_OUT_NAMES,
        n_coupled_steps=_SEED_N_COUPLED_STEPS,
        n_initial_conditions=1,
        data_dir=tmp_path / "data",
    )
    checkpoint_path = save_coupled_stepper(
        tmp_path,
        ocean_in_names=_SEED_OCEAN_IN_NAMES,
        ocean_out_names=_SEED_OCEAN_OUT_NAMES,
        atmos_in_names=_SEED_ATMOS_IN_NAMES,
        atmos_out_names=_SEED_ATMOS_OUT_NAMES,
        dataset_info=dataset_info,
        ocean_timedelta=mock_data.ocean.timedelta,
        atmosphere_timedelta=mock_data.atmosphere.timedelta,
        atmosphere_builder=ModuleSelector(
            type="prebuilt", config={"module": AddOneWithNoise()}
        ),
    )
    assert isinstance(checkpoint_path, str)
    return checkpoint_path, mock_data


def _run_seeded_evaluator(
    run_dir: pathlib.Path,
    checkpoint_path: str,
    mock_data: MockCoupledData,
    seed: int | None,
    coupled_steps_in_memory: int = 1,
) -> np.ndarray:
    """Run the coupled evaluator entrypoint, returning the atmosphere prognostic."""
    run_dir.mkdir()
    config = InferenceEvaluatorConfig(
        experiment_dir=str(run_dir),
        n_coupled_steps=_SEED_N_COUPLED_STEPS,
        coupled_steps_in_memory=coupled_steps_in_memory,
        checkpoint_path=checkpoint_path,
        logging=LoggingConfig(
            log_to_screen=False, log_to_file=False, log_to_wandb=True
        ),
        loader=InferenceDataLoaderConfig(
            dataset=CoupledDatasetWithOptionalOceanConfig(
                ocean=XarrayDataConfig(data_path=mock_data.ocean.data_dir),
                atmosphere=XarrayDataConfig(data_path=mock_data.atmosphere.data_dir),
            ),
            start_indices=InferenceInitialConditionIndices(
                first=0, n_initial_conditions=1, interval=1
            ),
        ),
        data_writer=CoupledDataWriterConfig(
            ocean=DataWriterConfig(
                save_prediction_files=False, save_monthly_files=False
            ),
            atmosphere=DataWriterConfig(
                save_prediction_files=True, save_monthly_files=False
            ),
        ),
        seed=seed,
    )
    config_filename = run_dir / "config.yaml"
    with open(config_filename, "w") as f:
        yaml.dump(dataclasses.asdict(config), f)
    with mock_wandb() as wandb:
        wandb.configure(log_to_wandb=True, metrics_log_dir=str(run_dir / "metrics"))
        main(yaml_config=str(config_filename))
    ds = xr.open_dataset(
        run_dir / "atmosphere" / "autoregressive_predictions.nc",
        decode_timedelta=False,
    )
    return ds["a_prog"].values


@pytest.mark.slow
def test_evaluator_seed_reproducible(tmp_path: pathlib.Path):
    """A seeded run is reproducible end-to-end and independent of
    ``coupled_steps_in_memory``, and a different seed gives a different answer
    (confirming the noise is active, so the reproducibility is not vacuous).
    """
    checkpoint_path, mock_data = _save_stochastic_coupled_stepper(tmp_path)
    seed0 = _run_seeded_evaluator(tmp_path / "s0", checkpoint_path, mock_data, 0)
    seed0_again = _run_seeded_evaluator(
        tmp_path / "s0_again", checkpoint_path, mock_data, 0
    )
    seed0_chunked = _run_seeded_evaluator(
        tmp_path / "s0_chunked",
        checkpoint_path,
        mock_data,
        0,
        coupled_steps_in_memory=_SEED_N_COUPLED_STEPS,
    )
    seed1 = _run_seeded_evaluator(tmp_path / "s1", checkpoint_path, mock_data, 1)

    np.testing.assert_array_equal(seed0, seed0_again)
    np.testing.assert_array_equal(seed0, seed0_chunked)
    assert not np.allclose(seed0, seed1)


def _run_evaluator_with_ocean_corrector(
    tmp_path: pathlib.Path,
    ocean_corrector: CorrectorSelector | None,
):
    ocean_in_names = ["o_prog", "sst", "mask_0", "a_diag"]
    ocean_out_names = ["o_prog", "sst", "o_diag"]
    atmos_in_names = ["a_prog", "surface_temperature", "ocean_fraction"]
    atmos_out_names = ["a_prog", "surface_temperature", "a_diag"]
    n_coupled_steps = 2
    n_initial_conditions = 1
    dataset_info, mock_data = _create_dataset_info_for_stepper(
        ocean_in_names=ocean_in_names,
        ocean_out_names=ocean_out_names,
        atmos_in_names=atmos_in_names,
        atmos_out_names=atmos_out_names,
        n_coupled_steps=n_coupled_steps,
        n_initial_conditions=n_initial_conditions,
        data_dir=tmp_path / "stepper_data",
    )
    if ocean_corrector is not None:
        seed_negative_values(
            os.path.join(mock_data.ocean.data_dir, "data.nc"), "o_prog"
        )
    checkpoint_path = save_coupled_stepper(
        tmp_path,
        ocean_in_names=ocean_in_names,
        ocean_out_names=ocean_out_names,
        atmos_in_names=atmos_in_names,
        atmos_out_names=atmos_out_names,
        dataset_info=dataset_info,
        ocean_timedelta=mock_data.ocean.timedelta,
        atmosphere_timedelta=mock_data.atmosphere.timedelta,
        ocean_corrector=ocean_corrector,
    )
    return inference_helper(
        tmp_path=tmp_path,
        ocean_in_names=ocean_in_names,
        ocean_out_names=ocean_out_names,
        atmos_in_names=atmos_in_names,
        atmos_out_names=atmos_out_names,
        n_coupled_steps=n_coupled_steps,
        coupled_steps_in_memory=1,
        n_initial_conditions=n_initial_conditions,
        checkpoint_path=checkpoint_path,
        mock_data=mock_data,
    )


@pytest.mark.medium_duration
def test_evaluator_logs_correction_metrics_per_realm(tmp_path: pathlib.Path):
    wandb_logs = _run_evaluator_with_ocean_corrector(
        tmp_path,
        ocean_corrector=CorrectorSelector(
            "ocean_corrector", {"force_positive_names": ["o_prog"]}
        ),
    )
    magnitude_key = "inference/time_mean_norm/correction_magnitude/o_prog"
    logs_with_magnitude = [log for log in wandb_logs if magnitude_key in log]
    assert len(logs_with_magnitude) > 0
    # the negative-seeded data makes the force_positive clamp fire, so the
    # logged correction magnitude is nonzero
    for log in logs_with_magnitude:
        assert log[magnitude_key] > 0.0
    # the corrector-less atmosphere logs no correction metrics
    all_keys = {key for log in wandb_logs for key in log}
    correction_keys = {key for key in all_keys if "correction" in key}
    assert correction_keys
    assert all("o_prog" in key for key in correction_keys)


@pytest.mark.medium_duration
def test_evaluator_logs_no_correction_metrics_without_corrector(
    tmp_path: pathlib.Path,
):
    wandb_logs = _run_evaluator_with_ocean_corrector(tmp_path, ocean_corrector=None)
    all_keys = {key for log in wandb_logs for key in log}
    assert not any("correction" in key for key in all_keys)


def save_coupled_stepper_with_ema(
    tmp_path: pathlib.Path, standalone: bool
) -> tuple[
    str | StandaloneComponentCheckpointsConfig, Callable[[CoupledStepper, bool], None]
]:
    """Save coupled checkpoint(s) with EMA weights, as in a training ckpt.tar.

    Args:
        tmp_path: Directory to save to.
        standalone: Whether to save two standalone component checkpoints
            instead of one coupled checkpoint.

    Returns:
        The checkpoint path config, and a function asserting that a loaded
        stepper holds the EMA weights (if its second argument is True) or the
        stepper weights.
    """
    ocean_in_names = ["o_exog", "sst", "a_diag"]
    ocean_out_names = ["sst"]
    atmos_in_names = ["exog", "ocean_fraction", "surface_temperature"]
    atmos_out_names = ["a_diag", "surface_temperature"]
    dataset_info, _ = _create_dataset_info_for_stepper(
        ocean_in_names=ocean_in_names,
        ocean_out_names=ocean_out_names,
        atmos_in_names=atmos_in_names,
        atmos_out_names=atmos_out_names,
        n_coupled_steps=1,
        n_initial_conditions=1,
        data_dir=tmp_path / "stepper_data",
    )
    checkpoint_path = save_coupled_stepper(
        tmp_path,
        ocean_in_names=ocean_in_names,
        ocean_out_names=ocean_out_names,
        atmos_in_names=atmos_in_names,
        atmos_out_names=atmos_out_names,
        dataset_info=dataset_info,
        save_standalone_component_checkpoints=standalone,
        ocean_builder=ModuleSelector(
            type="prebuilt", config={"module": ScaledIdentity()}
        ),
        atmosphere_builder=ModuleSelector(
            type="prebuilt", config={"module": ScaledIdentity()}
        ),
    )
    if isinstance(checkpoint_path, StandaloneComponentCheckpointsConfig):
        ocean_weights = save_checkpoint_with_ema(
            load_single_stepper(checkpoint_path.ocean.path),
            checkpoint_path.ocean.path,
        )
        atmosphere_weights = save_checkpoint_with_ema(
            load_single_stepper(checkpoint_path.atmosphere.path),
            checkpoint_path.atmosphere.path,
        )

        def check(stepper: CoupledStepper, expect_ema: bool):
            assert_parameters_equal(
                stepper.ocean.modules, ocean_weights[int(expect_ema)]
            )
            assert_parameters_equal(
                stepper.atmosphere.modules, atmosphere_weights[int(expect_ema)]
            )

    else:
        weights = save_checkpoint_with_ema(
            load_stepper(checkpoint_path), checkpoint_path
        )

        def check(stepper: CoupledStepper, expect_ema: bool):
            assert_parameters_equal(stepper.modules, weights[int(expect_ema)])

    return checkpoint_path, check


@pytest.mark.parametrize("standalone", [False, True])
@pytest.mark.parametrize(
    "use_ema_if_available, expect_ema",
    [(None, True), (True, True), (False, False)],
    ids=["default", "enabled", "disabled"],
)
def test_inference_evaluator_config_load_stepper_uses_ema_weights(
    tmp_path: pathlib.Path,
    standalone: bool,
    use_ema_if_available: bool | None,
    expect_ema: bool,
):
    checkpoint_path, check = save_coupled_stepper_with_ema(tmp_path, standalone)
    config = InferenceEvaluatorConfig(
        experiment_dir=str(tmp_path),
        n_coupled_steps=1,
        checkpoint_path=checkpoint_path,
        logging=LoggingConfig(),
        loader=InferenceDataLoaderConfig(
            dataset=CoupledDatasetWithOptionalOceanConfig(
                atmosphere=XarrayDataConfig(data_path="unused")
            ),
            start_indices=InferenceInitialConditionIndices(
                n_initial_conditions=1, first=0, interval=1
            ),
        ),
    )
    if use_ema_if_available is not None:
        config = dataclasses.replace(config, use_ema_if_available=use_ema_if_available)

    check(config.load_stepper(), expect_ema)


def test_load_coupled_stepper_uses_stepper_weights_by_default(tmp_path: pathlib.Path):
    """Coupled warm starts (CoupledParameterInitConfig) load weights through
    load_coupled_stepper, and must keep getting the stepper weights of a
    checkpoint that has EMA weights.
    """
    checkpoint_path, check = save_coupled_stepper_with_ema(tmp_path, standalone=False)
    assert isinstance(checkpoint_path, str)

    check(load_coupled_stepper(checkpoint_path), False)
