import dataclasses
import os
import pathlib
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
import xarray as xr
import yaml

from fme.ace.data_loading.inference import InferenceInitialConditionIndices
from fme.ace.inference.data_writer.main import DataWriterConfig
from fme.ace.inference.inference import ForcingDataLoaderConfig
from fme.ace.stepper import StepperOverrideConfig
from fme.ace.testing import add_ocean_area_statics
from fme.core.area_weights_provider import (
    CHECKPOINT_KEY,
    AreaWeightsProviderABC,
    CosLatAreaWeightsProvider,
    checkpoint_null_reason,
)
from fme.core.dataset.xarray import XarrayDataConfig
from fme.core.logging_utils import LoggingConfig
from fme.core.registry.corrector import CorrectorSelector
from fme.core.registry.module import ModuleSelector
from fme.core.testing import mock_wandb
from fme.coupled.data_loading.inference import CoupledForcingDataLoaderConfig
from fme.coupled.data_loading.test_data_loader import (
    N_LAT,
    N_LON,
    create_coupled_data_on_disk,
)
from fme.coupled.dataset_info import CoupledDatasetInfo
from fme.coupled.inference.data_writer import CoupledDataWriterConfig
from fme.coupled.inference.evaluator import (
    StandaloneComponentCheckpointsConfig,
    StandaloneComponentConfig,
    load_stepper_config,
)
from fme.coupled.inference.inference import (
    ComponentInitialConditionConfig,
    CoupledInitialConditionConfig,
    InferenceConfig,
    main,
)
from fme.coupled.inference.test_evaluator import (
    _create_dataset_info_for_stepper,
    ocean_area_statics,
    save_coupled_stepper,
    save_coupled_stepper_with_ema,
    seed_negative_values,
)
from fme.coupled.test_stepper import (
    AddOneWithNoise,
    CoupledDatasetInfoBuilder,
    TimesTwo,
)


def _setup(
    ocean_in_names: list[str],
    ocean_out_names: list[str],
    atmos_in_names: list[str],
    atmos_out_names: list[str],
    tmp_path: pathlib.Path,
    n_coupled_steps: int,
    coupled_steps_in_memory: int,
    n_initial_conditions: int,
    empty_ocean_forcing: bool = False,
    atmosphere_times_offset: int = 0,
    atmosphere_builder: ModuleSelector | None = None,
    ocean_corrector: CorrectorSelector | None = None,
    seed_negative_ocean_variable: str | None = None,
    atmosphere_corrector: CorrectorSelector | None = None,
    seed_negative_atmosphere_variable: str | None = None,
    ocean_save_step_diagnostics: bool = False,
    atmosphere_save_step_diagnostics: bool = False,
    ocean_area_weights_provider: AreaWeightsProviderABC | None = None,
):
    all_ocean_names = set(ocean_in_names + ocean_out_names)
    all_atmos_names = set(atmos_in_names + atmos_out_names)

    # variables with larger ocean timestep
    ocean_names = list(all_ocean_names - set(atmos_out_names))
    # variables with smaller atmosphere timestep
    atmos_names = list(all_atmos_names - set(ocean_out_names))

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    # create_coupled_data_on_disk already accounts for one initial condition
    atmos_steps_per_ocean_step = 2
    n_extra_initial_conditions = n_initial_conditions - 1
    n_forward_times_ocean = n_coupled_steps + n_extra_initial_conditions
    n_forward_times_atmos = n_forward_times_ocean * atmos_steps_per_ocean_step
    mock_data = create_coupled_data_on_disk(
        data_dir,
        n_forward_times_ocean=n_forward_times_ocean,
        n_forward_times_atmosphere=n_forward_times_atmos,
        ocean_names=ocean_names,
        atmosphere_names=atmos_names,
        n_levels_ocean=1,
        n_levels_atmosphere=1,
        atmosphere_start_time_offset_from_ocean=atmosphere_times_offset,
    )
    if seed_negative_ocean_variable is not None:
        seed_negative_values(
            os.path.join(mock_data.ocean.data_dir, "data.nc"),
            seed_negative_ocean_variable,
        )
    if seed_negative_atmosphere_variable is not None:
        seed_negative_values(
            os.path.join(mock_data.atmosphere.data_dir, "data.nc"),
            seed_negative_atmosphere_variable,
        )
    dataset_info = CoupledDatasetInfoBuilder(
        vcoord=mock_data.vcoord,
        hcoord=mock_data.hcoord,
        ocean_timestep=mock_data.ocean.timestep,
        atmos_timestep=mock_data.atmosphere.timestep,
        ocean_spatial_mask_provider=mock_data.ocean.spatial_mask_provider,
        atmos_spatial_mask_provider=mock_data.atmosphere.spatial_mask_provider,
    ).dataset_info
    if ocean_area_weights_provider is not None:
        dataset_info = CoupledDatasetInfo(
            ocean=dataset_info.ocean.with_area_weights_provider(
                ocean_area_weights_provider
            ),
            atmosphere=dataset_info.atmosphere,
        )
    checkpoint_path = save_coupled_stepper(
        tmp_path,
        ocean_in_names=ocean_in_names,
        ocean_out_names=ocean_out_names,
        atmos_in_names=atmos_in_names,
        atmos_out_names=atmos_out_names,
        dataset_info=dataset_info,
        save_standalone_component_checkpoints=True,
        ocean_timedelta=mock_data.ocean.timedelta,
        atmosphere_timedelta=mock_data.atmosphere.timedelta,
        atmosphere_builder=atmosphere_builder,
        ocean_corrector=ocean_corrector,
        atmosphere_corrector=atmosphere_corrector,
    )
    if empty_ocean_forcing:
        atmos_forcing_config = mock_data.dataset_config.atmosphere
        forcing_loader = CoupledForcingDataLoaderConfig(
            ocean=None,
            atmosphere=ForcingDataLoaderConfig(
                dataset=atmos_forcing_config, num_data_workers=0
            ),
        )
    else:
        ocean_config = mock_data.dataset_config.ocean
        assert ocean_config is not None
        forcing_loader = CoupledForcingDataLoaderConfig(
            ocean=ForcingDataLoaderConfig(dataset=ocean_config, num_data_workers=0),
            atmosphere=ForcingDataLoaderConfig(
                dataset=mock_data.dataset_config.atmosphere, num_data_workers=0
            ),
        )

    config = InferenceConfig(
        experiment_dir=str(tmp_path),
        n_coupled_steps=n_coupled_steps,
        checkpoint_path=checkpoint_path,
        logging=LoggingConfig(log_to_screen=True, log_to_file=False, log_to_wandb=True),
        initial_condition=CoupledInitialConditionConfig(
            ocean=ComponentInitialConditionConfig(
                os.path.join(mock_data.ocean.data_dir, "data.nc"),
            ),
            atmosphere=ComponentInitialConditionConfig(
                os.path.join(mock_data.atmosphere.data_dir, "data.nc"),
            ),
            start_indices=InferenceInitialConditionIndices(
                first=0, n_initial_conditions=n_initial_conditions
            ),
        ),
        forcing_loader=forcing_loader,
        data_writer=CoupledDataWriterConfig(
            ocean=DataWriterConfig(
                save_prediction_files=True,
                save_monthly_files=True,
                save_step_diagnostics=ocean_save_step_diagnostics,
            ),
            atmosphere=DataWriterConfig(
                save_prediction_files=True,
                save_monthly_files=True,
                save_step_diagnostics=atmosphere_save_step_diagnostics,
            ),
        ),
        coupled_steps_in_memory=coupled_steps_in_memory,
    )
    return config, mock_data, atmos_steps_per_ocean_step


def test_inference_n_coupled_steps_divisible_by_coupled_steps_in_memory():
    with pytest.raises(
        ValueError,
        match="n_coupled_steps must be divisible by coupled_steps_in_memory",
    ):
        InferenceConfig(
            experiment_dir="test",
            n_coupled_steps=3,
            checkpoint_path="test.pt",
            logging=MagicMock(),
            initial_condition=MagicMock(),
            forcing_loader=MagicMock(),
            coupled_steps_in_memory=2,
        )


def test_inference_rejects_top_level_override_with_standalone_checkpoint():
    standalone = StandaloneComponentCheckpointsConfig(
        ocean=StandaloneComponentConfig(timedelta="2D", path="ocean.pt"),
        atmosphere=StandaloneComponentConfig(timedelta="1D", path="atmos.pt"),
    )
    with pytest.raises(ValueError, match="single coupled checkpoint"):
        InferenceConfig(
            experiment_dir="test",
            n_coupled_steps=2,
            checkpoint_path=standalone,
            logging=MagicMock(),
            initial_condition=MagicMock(),
            forcing_loader=MagicMock(),
            atmosphere_stepper_override=StepperOverrideConfig(
                prescribed_prognostic_names=["a_prog"]
            ),
        )


def test_inference_config_threads_ocean_override_to_forcing_window(
    tmp_path: pathlib.Path,
):
    """InferenceConfig routes an ocean override into the loaded stepper config so
    prescribed prognostics appear in the ocean forcing window.
    """
    ocean_in_names = ["o_exog", "exog", "sst", "a_diag", "sfc_temp", "thetao_18"]
    ocean_out_names = ["sst", "thetao_18"]
    atmos_in_names = ["exog", "ocean_fraction", "sfc_temp"]
    atmos_out_names = ["a_diag", "sfc_temp"]
    dataset_info, _ = _create_dataset_info_for_stepper(
        ocean_in_names=ocean_in_names,
        ocean_out_names=ocean_out_names,
        atmos_in_names=atmos_in_names,
        atmos_out_names=atmos_out_names,
        n_coupled_steps=2,
        n_initial_conditions=1,
        data_dir=tmp_path / "stepper_data",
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

    config = InferenceConfig(
        experiment_dir=str(tmp_path),
        n_coupled_steps=2,
        checkpoint_path=ckpt,
        logging=MagicMock(),
        initial_condition=MagicMock(),
        forcing_loader=MagicMock(),
        ocean_stepper_override=StepperOverrideConfig(
            prescribed_prognostic_names=["thetao_18"]
        ),
    )
    assert "thetao_18" not in load_stepper_config(ckpt).ocean_forcing_window_names
    stepper_config = config.load_stepper_config()
    assert "thetao_18" in stepper_config.ocean_forcing_window_names


@pytest.mark.parametrize(
    ("n_coupled_steps,coupled_steps_in_memory,n_initial_conditions"),
    [
        (2, 2, 3),
        (4, 1, 1),
        (3, 1, 2),
    ],
)
@pytest.mark.medium_duration
def test_inference(
    tmp_path: pathlib.Path,
    n_coupled_steps: int,
    coupled_steps_in_memory: int,
    n_initial_conditions: int,
):
    ocean_in_names = ["o_prog", "sst", "mask_0", "a_diag"]
    ocean_out_names = ["o_prog", "sst", "o_diag"]
    atmos_in_names = ["a_prog", "surface_temperature", "forcing_var", "ocean_fraction"]
    atmos_out_names = ["a_prog", "surface_temperature", "a_diag"]

    config, mock_data, atmos_steps_per_ocean_step = _setup(
        ocean_in_names=ocean_in_names,
        ocean_out_names=ocean_out_names,
        atmos_in_names=atmos_in_names,
        atmos_out_names=atmos_out_names,
        tmp_path=tmp_path,
        n_coupled_steps=n_coupled_steps,
        coupled_steps_in_memory=coupled_steps_in_memory,
        n_initial_conditions=n_initial_conditions,
    )
    config_filename = tmp_path / "config.yaml"
    with open(config_filename, "w") as f:
        yaml.dump(dataclasses.asdict(config), f)

    with mock_wandb() as wandb:
        wandb.configure(log_to_wandb=True, metrics_log_dir=str(tmp_path / "metrics"))
        main(yaml_config=str(config_filename))
        wandb_logs = wandb.get_logs()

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

    ds_atmosphere = xr.open_dataset(
        tmp_path / "atmosphere/autoregressive_predictions.nc", decode_timedelta=False
    )
    for var in atmos_out_names:
        assert (
            var in ds_atmosphere.data_vars
        ), f"Variable {var} not found in atmosphere dataset"
        assert ds_atmosphere[var].sizes == {
            "time": n_coupled_steps * atmos_steps_per_ocean_step,
            "sample": n_initial_conditions,
            "lat": mock_data.img_shape[0],
            "lon": mock_data.img_shape[1],
        }
    ds_ocean = xr.open_dataset(
        tmp_path / "ocean/autoregressive_predictions.nc", decode_timedelta=False
    )
    for var in ocean_out_names:
        assert var in ds_ocean.data_vars, f"Variable {var} not found in ocean dataset"
        assert ds_ocean[var].sizes == {
            "time": n_coupled_steps,
            "sample": n_initial_conditions,
            "lat": mock_data.img_shape[0],
            "lon": mock_data.img_shape[1],
        }


@pytest.mark.parametrize(
    "checkpoint_has_provider, empty_ocean_forcing",
    [(False, False), (True, False), (True, True)],
)
def test_inference_area_weights_come_from_checkpoint(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    checkpoint_has_provider: bool,
    empty_ocean_forcing: bool,
):
    """Aggregators use the checkpoint's ocean area weights, with or without
    an ocean forcing store; a checkpoint without them gets latitude weights
    even when the ocean store holds areacello and sea_surface_fraction."""
    areacello, sea_surface_fraction, provider = ocean_area_statics((N_LAT, N_LON))
    config, mock_data, _ = _setup(
        ocean_in_names=["o_prog", "sst", "a_diag"]
        + ([] if empty_ocean_forcing else ["mask_0"]),
        ocean_out_names=["o_prog", "sst", "o_diag"],
        atmos_in_names=[
            "a_prog",
            "surface_temperature",
            "forcing_var",
            "ocean_fraction",
        ],
        atmos_out_names=["a_prog", "surface_temperature", "a_diag"],
        tmp_path=tmp_path,
        n_coupled_steps=2,
        coupled_steps_in_memory=2,
        n_initial_conditions=1,
        empty_ocean_forcing=empty_ocean_forcing,
        ocean_area_weights_provider=provider if checkpoint_has_provider else None,
    )
    if not checkpoint_has_provider:
        add_ocean_area_statics(
            os.path.join(mock_data.ocean.data_dir, "data.nc"),
            areacello,
            sea_surface_fraction,
        )
    logged: dict[str | None, list] = {}
    monkeypatch.setattr(
        "fme.core.dataset_info.log_area_weighting",
        lambda provider, null_reason, source, realm=None: logged.setdefault(
            realm, []
        ).append((provider, null_reason, source)),
    )
    config_filename = tmp_path / "config.yaml"
    with open(config_filename, "w") as f:
        yaml.dump(dataclasses.asdict(config), f)
    with mock_wandb() as wandb:
        wandb.configure(log_to_wandb=True, metrics_log_dir=str(tmp_path / "metrics"))
        main(yaml_config=str(config_filename))
    assert set(logged) == {"atmosphere", "ocean"}
    assert len(logged["atmosphere"]) == 1
    [(ocean_provider, ocean_null_reason, source)] = logged["ocean"]
    assert source == "checkpoint"
    if checkpoint_has_provider:
        assert ocean_provider == provider
    else:
        assert ocean_provider == CosLatAreaWeightsProvider
        assert ocean_null_reason == checkpoint_null_reason({CHECKPOINT_KEY: None})


@pytest.mark.parametrize(
    "atmosphere_times_offset",
    [
        0,
        1,
    ],
)
@pytest.mark.medium_duration
def test_inference_with_empty_ocean_forcing(
    tmp_path: pathlib.Path,
    atmosphere_times_offset: int,
):
    n_coupled_steps = 2
    coupled_steps_in_memory = 2
    n_initial_conditions = 3
    ocean_in_names = ["o_prog", "sst", "a_diag"]
    ocean_out_names = ["o_prog", "sst", "o_diag"]
    atmos_in_names = ["a_prog", "surface_temperature", "forcing_var", "ocean_fraction"]
    atmos_out_names = ["a_prog", "surface_temperature", "a_diag"]

    config, mock_data, atmos_steps_per_ocean_step = _setup(
        ocean_in_names=ocean_in_names,
        ocean_out_names=ocean_out_names,
        atmos_in_names=atmos_in_names,
        atmos_out_names=atmos_out_names,
        tmp_path=tmp_path,
        n_coupled_steps=n_coupled_steps,
        coupled_steps_in_memory=coupled_steps_in_memory,
        n_initial_conditions=n_initial_conditions,
        empty_ocean_forcing=True,
        atmosphere_times_offset=atmosphere_times_offset,
    )
    config_filename = tmp_path / "config.yaml"
    with open(config_filename, "w") as f:
        yaml.dump(dataclasses.asdict(config), f)

    with mock_wandb() as wandb:
        wandb.configure(log_to_wandb=True, metrics_log_dir=str(tmp_path / "metrics"))
        main(yaml_config=str(config_filename))


def _run_seeded_inference(
    run_dir: pathlib.Path, base_config: InferenceConfig, seed: int | None
) -> np.ndarray:
    """Run the coupled inference entrypoint, returning the atmosphere prognostic."""
    run_dir.mkdir()
    config = dataclasses.replace(base_config, experiment_dir=str(run_dir), seed=seed)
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
def test_inference_seed_reproducible(tmp_path: pathlib.Path):
    """A seeded run is reproducible end-to-end, and a different seed gives a
    different answer (so the reproducibility is not vacuous). Independence from
    ``coupled_steps_in_memory`` is covered on the evaluator entrypoint, which
    shares the seeding path.
    """
    config, _, _ = _setup(
        ocean_in_names=["o_prog", "sst", "mask_0", "a_diag"],
        ocean_out_names=["o_prog", "sst", "o_diag"],
        atmos_in_names=["a_prog", "surface_temperature", "ocean_fraction"],
        atmos_out_names=["a_prog", "surface_temperature", "a_diag"],
        tmp_path=tmp_path,
        n_coupled_steps=2,
        coupled_steps_in_memory=1,
        n_initial_conditions=1,
        atmosphere_builder=ModuleSelector(
            type="prebuilt", config={"module": AddOneWithNoise()}
        ),
    )
    seed0 = _run_seeded_inference(tmp_path / "s0", config, 0)
    seed0_again = _run_seeded_inference(tmp_path / "s0_again", config, 0)
    seed1 = _run_seeded_inference(tmp_path / "s1", config, 1)

    np.testing.assert_array_equal(seed0, seed0_again)
    assert not np.allclose(seed0, seed1)


def _setup_with_correctors(
    tmp_path: pathlib.Path,
    n_coupled_steps: int,
    ocean_save_step_diagnostics: bool,
    atmosphere_save_step_diagnostics: bool,
    with_atmosphere_corrector: bool = False,
):
    """Ocean corrector force-positive on ``o_prog``; optionally an atmosphere
    corrector force-positive on ``a_prog``. Both variables are seeded negative,
    and both modules are sign-preserving, so each clamp fires.
    """
    ocean_in_names = ["o_prog", "sst", "mask_0", "a_diag"]
    ocean_out_names = ["o_prog", "sst", "o_diag"]
    atmos_in_names = ["a_prog", "surface_temperature", "forcing_var", "ocean_fraction"]
    atmos_out_names = ["a_prog", "surface_temperature", "a_diag"]
    return _setup(
        ocean_in_names=ocean_in_names,
        ocean_out_names=ocean_out_names,
        atmos_in_names=atmos_in_names,
        atmos_out_names=atmos_out_names,
        tmp_path=tmp_path,
        n_coupled_steps=n_coupled_steps,
        coupled_steps_in_memory=1,
        n_initial_conditions=1,
        atmosphere_builder=(
            ModuleSelector(type="prebuilt", config={"module": TimesTwo()})
            if with_atmosphere_corrector
            else None
        ),
        ocean_corrector=CorrectorSelector(
            "ocean_corrector", {"force_positive_names": ["o_prog"]}
        ),
        seed_negative_ocean_variable="o_prog",
        atmosphere_corrector=(
            CorrectorSelector(
                "atmosphere_corrector", {"force_positive_names": ["a_prog"]}
            )
            if with_atmosphere_corrector
            else None
        ),
        seed_negative_atmosphere_variable=(
            "a_prog" if with_atmosphere_corrector else None
        ),
        ocean_save_step_diagnostics=ocean_save_step_diagnostics,
        atmosphere_save_step_diagnostics=atmosphere_save_step_diagnostics,
    )


def _run_inference(
    tmp_path: pathlib.Path, config: InferenceConfig
) -> list[dict[str, Any]]:
    config_filename = tmp_path / "config.yaml"
    with open(config_filename, "w") as f:
        yaml.dump(dataclasses.asdict(config), f)
    with mock_wandb() as wandb:
        wandb.configure(log_to_wandb=True, metrics_log_dir=str(tmp_path / "metrics"))
        main(yaml_config=str(config_filename))
        return wandb.get_logs()


@pytest.mark.parametrize("with_atmosphere_corrector", [False, True])
@pytest.mark.medium_duration
def test_inference_writes_step_diagnostics_per_realm(
    tmp_path: pathlib.Path, with_atmosphere_corrector: bool
):
    n_coupled_steps = 2
    config, _, atmos_steps_per_ocean_step = _setup_with_correctors(
        tmp_path,
        n_coupled_steps=n_coupled_steps,
        ocean_save_step_diagnostics=True,
        atmosphere_save_step_diagnostics=True,
        with_atmosphere_corrector=with_atmosphere_corrector,
    )
    wandb_logs = _run_inference(tmp_path, config)
    deltas_path = tmp_path / "ocean" / "step_diagnostics" / "correction_deltas.nc"
    assert deltas_path.exists()
    ds = xr.open_dataset(deltas_path, decode_timedelta=False)
    # the force_positive corrector declares only the force-positive variable,
    # on the ocean's own time axis
    assert set(ds.data_vars) == {"o_prog"}
    assert ds["o_prog"].sizes["time"] == n_coupled_steps
    # the negative-seeded data makes the clamp fire, so a nonzero delta
    # reaches the writer
    assert np.nansum(np.abs(ds["o_prog"].values)) > 0
    atmos_deltas_path = (
        tmp_path / "atmosphere" / "step_diagnostics" / "correction_deltas.nc"
    )
    corrected_names = ["o_prog"]
    if with_atmosphere_corrector:
        corrected_names.append("a_prog")
        ds_atmos = xr.open_dataset(atmos_deltas_path, decode_timedelta=False)
        assert set(ds_atmos.data_vars) == {"a_prog"}
        assert (
            ds_atmos["a_prog"].sizes["time"]
            == n_coupled_steps * atmos_steps_per_ocean_step
        )
        assert np.nansum(np.abs(ds_atmos["a_prog"].values)) > 0
    else:
        assert not atmos_deltas_path.exists()
    # each corrected realm logs correction metrics, normalized by its stepper
    for name in corrected_names:
        magnitude_key = f"inference/time_mean_norm/correction_magnitude/{name}"
        assert any(log.get(magnitude_key, 0.0) > 0.0 for log in wandb_logs)
    correction_keys = {key for log in wandb_logs for key in log if "correction" in key}
    assert all(any(name in key for name in corrected_names) for key in correction_keys)


@pytest.mark.medium_duration
def test_inference_no_step_diagnostics_by_default(tmp_path: pathlib.Path):
    config, _, _ = _setup_with_correctors(
        tmp_path,
        n_coupled_steps=2,
        ocean_save_step_diagnostics=False,
        atmosphere_save_step_diagnostics=False,
    )
    _run_inference(tmp_path, config)
    assert not (tmp_path / "ocean" / "step_diagnostics").exists()
    assert not (tmp_path / "atmosphere" / "step_diagnostics").exists()


@pytest.mark.parametrize("standalone", [False, True])
@pytest.mark.parametrize(
    "use_ema_if_available, expect_ema",
    [(None, True), (False, False)],
    ids=["default", "disabled"],
)
def test_inference_config_load_stepper_uses_ema_weights(
    tmp_path: pathlib.Path,
    standalone: bool,
    use_ema_if_available: bool | None,
    expect_ema: bool,
):
    checkpoint_path, check = save_coupled_stepper_with_ema(tmp_path, standalone)
    config = InferenceConfig(
        experiment_dir=str(tmp_path),
        n_coupled_steps=1,
        checkpoint_path=checkpoint_path,
        logging=LoggingConfig(),
        initial_condition=CoupledInitialConditionConfig(
            ocean=ComponentInitialConditionConfig(path="unused"),
            atmosphere=ComponentInitialConditionConfig(path="unused"),
        ),
        forcing_loader=CoupledForcingDataLoaderConfig(
            atmosphere=ForcingDataLoaderConfig(
                dataset=XarrayDataConfig(data_path="unused")
            )
        ),
    )
    if use_ema_if_available is not None:
        config = dataclasses.replace(config, use_ema_if_available=use_ema_if_available)

    check(config.load_stepper(), expect_ema)


def test_inference_with_output_only_sst(tmp_path: pathlib.Path):
    config, _, _ = _setup(
        ocean_in_names=["o_prog", "mask_0", "a_diag"],
        ocean_out_names=["o_prog", "sst", "o_diag"],
        atmos_in_names=["a_prog", "surface_temperature", "ocean_fraction"],
        atmos_out_names=["a_prog", "surface_temperature", "a_diag"],
        tmp_path=tmp_path,
        n_coupled_steps=2,
        coupled_steps_in_memory=1,
        n_initial_conditions=1,
    )
    _run_inference(tmp_path, config)
    ds = xr.open_dataset(tmp_path / "ocean/autoregressive_predictions.nc")
    assert ds["sst"].sizes["time"] == 2
