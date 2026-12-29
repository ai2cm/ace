import copy
import dataclasses
import datetime
from collections import namedtuple
from collections.abc import Iterable
from typing import Literal
from unittest.mock import Mock, patch

import pytest
import torch

import fme
from fme.ace.data_loading.batch_data import BatchData
from fme.ace.stepper import StepperConfig
from fme.ace.testing import get_batch_data
from fme.core.coordinates import (
    DepthCoordinate,
    HybridSigmaPressureCoordinate,
    LatLonCoordinates,
    NullVerticalCoordinate,
    VerticalCoordinate,
)
from fme.core.corrector.atmosphere import AtmosphereCorrectorConfig
from fme.core.corrector.registry import CorrectionSequence
from fme.core.corrector.state import CorrectorState
from fme.core.dataset_info import DatasetInfo
from fme.core.loss import StepLossConfig
from fme.core.normalizer import NetworkAndLossNormalizationConfig, NormalizationConfig
from fme.core.ocean import OceanConfig, SlabOceanConfig
from fme.core.optimization import (
    NullOptimization,
    OptimizationConfig,
    build_optimization_dict,
)
from fme.core.rand import randn_like
from fme.core.random_state import RandomState
from fme.core.registry.corrector import CorrectorSelector
from fme.core.registry.module import ModuleSelector
from fme.core.spatial_mask_provider import SpatialMaskProvider
from fme.core.step.single_module import SingleModuleStep, SingleModuleStepConfig
from fme.core.step.step import StepSelector
from fme.core.testing import trivial_network_and_loss_normalization
from fme.core.typing_ import TensorMapping
from fme.core.var_masking import UniformMaskingConfig, VariableMaskingConfig
from fme.coupled.dataset_info import CoupledDatasetInfo

from .data_loading.batch_data import (
    CoupledBatchData,
    CoupledPairedData,
    CoupledPrognosticState,
)
from .data_loading.data_typing import (
    CoupledHorizontalCoordinates,
    CoupledVerticalCoordinate,
)
from .stepper import (
    ComponentConfig,
    ComponentTrainingConfig,
    CoupledOceanFractionConfig,
    CoupledParameterInitConfig,
    CoupledStepper,
    CoupledStepperConfig,
    CoupledTrainStepper,
    CoupledTrainStepperConfig,
    ObjectivePerBatchConfig,
)

NZ = 3  # number of vertical interface levels in mock data from get_data
N_LAT = 5
N_LON = 5
LON, LAT = torch.linspace(0, 360, N_LON), torch.linspace(-89.5, 89.5, N_LAT)
OCEAN_TIMEDELTA = "2D"
ATMOS_TIMEDELTA = "1D"
OCEAN_TIMESTEP = datetime.timedelta(days=2)
ATMOS_TIMESTEP = datetime.timedelta(days=1)


ATMOS_STEPPER_CONFIG = StepperConfig(
    step=StepSelector(
        type="single_module",
        config=dataclasses.asdict(
            SingleModuleStepConfig(
                builder=ModuleSelector(
                    type="SphericalFourierNeuralOperatorNet",
                    config={"scale_factor": 1, "embed_dim": 1, "num_layers": 1},
                ),
                in_names=["a", "f"],
                out_names=["a"],
                normalization=trivial_network_and_loss_normalization(["a", "f"]),
                ocean=OceanConfig(
                    surface_temperature_name="a",
                    ocean_fraction_name="f",
                ),
            ),
        ),
    ),
)

OCEAN_STEPPER_CONFIG = StepperConfig(
    step=StepSelector(
        type="single_module",
        config=dataclasses.asdict(
            SingleModuleStepConfig(
                builder=ModuleSelector(
                    type="SphericalFourierNeuralOperatorNet",
                    config={"scale_factor": 1, "embed_dim": 1, "num_layers": 1},
                ),
                in_names=["sst"],
                out_names=["sst"],
                normalization=trivial_network_and_loss_normalization(["sst"]),
            ),
        ),
    ),
)


@dataclasses.dataclass
class CoupledDatasetInfoBuilder:
    vcoord: CoupledVerticalCoordinate
    hcoord: CoupledHorizontalCoordinates | None = None
    ocean_timestep: datetime.timedelta = OCEAN_TIMESTEP
    atmos_timestep: datetime.timedelta = ATMOS_TIMESTEP
    ocean_spatial_mask_provider: SpatialMaskProvider = dataclasses.field(
        default_factory=lambda: SpatialMaskProvider()
    )
    atmos_spatial_mask_provider: SpatialMaskProvider = dataclasses.field(
        default_factory=lambda: SpatialMaskProvider()
    )

    def __post_init__(self):
        if self.hcoord is None:
            lat = torch.arange(N_LAT)
            lon = torch.arange(N_LON)
            self.hcoord = CoupledHorizontalCoordinates(
                ocean=LatLonCoordinates(lon=lon, lat=lat),
                atmosphere=LatLonCoordinates(lon=lon, lat=lat),
            )

    @property
    def dataset_info(self) -> CoupledDatasetInfo:
        assert self.hcoord is not None
        return CoupledDatasetInfo(
            ocean=DatasetInfo(
                horizontal_coordinates=self.hcoord.ocean,
                vertical_coordinate=self.vcoord.ocean,
                spatial_mask_provider=self.ocean_spatial_mask_provider,
                timestep=self.ocean_timestep,
            ),
            atmosphere=DatasetInfo(
                horizontal_coordinates=self.hcoord.atmosphere,
                vertical_coordinate=self.vcoord.atmosphere,
                spatial_mask_provider=self.atmos_spatial_mask_provider,
                timestep=self.atmos_timestep,
            ),
        )


ForcingInputs = namedtuple(
    "ForcingInputs", ["atmos_in", "atmos_out", "ocean_in", "ocean_out"]
)
ForcingExpectations = namedtuple(
    "ForcingExpectations",
    [
        "all_atmos",
        "atmos_exog",
        "atmos_to_ocean_forcings",
        "all_ocean",
        "ocean_exog",
        "ocean_to_atmos_forcings",
    ],
)

FORCING_TEST_PARAMS = [
    (
        ForcingInputs(["a", "c"], ["a", "b"], ["a", "c"], ["c", "d"]),
        ForcingExpectations(["a", "b"], [], ["a"], ["c", "d"], [], ["c"]),
    ),
    (
        ForcingInputs(["a", "c", "f"], ["a", "b"], ["a", "c"], ["c", "d"]),
        ForcingExpectations(["a", "b", "f"], ["f"], ["a"], ["c", "d"], [], ["c"]),
    ),
    (
        ForcingInputs(["a", "c"], ["a", "b"], ["a", "c", "f"], ["c", "d"]),
        ForcingExpectations(["a", "b"], [], ["a"], ["c", "d", "f"], ["f"], ["c"]),
    ),
    (
        ForcingInputs(["a", "c", "f"], ["a", "b"], ["b", "c", "f"], ["d"]),
        ForcingExpectations(
            ["a", "b", "c", "f"], ["c", "f"], ["b"], ["d"], ["c", "f"], []
        ),
    ),
    (
        ForcingInputs(["a", "c", "f"], ["a", "b"], ["b", "f"], ["d"]),
        ForcingExpectations(["a", "b", "c", "f"], ["c", "f"], ["b"], ["d"], ["f"], []),
    ),
]


@pytest.mark.parametrize(
    "inputs, expectations",
    FORCING_TEST_PARAMS,
)
def test_config_names(inputs, expectations):
    # atmosphere and ocean have the same surface temperature name
    atmos_in = inputs.atmos_in + ["a_sfc_temp", "frac"]
    atmos_out = inputs.atmos_out + ["a_sfc_temp"]
    atmosphere = ComponentConfig(
        timedelta="6h",
        stepper=StepperConfig(
            step=StepSelector(
                type="single_module",
                config=dataclasses.asdict(
                    SingleModuleStepConfig(
                        builder=ModuleSelector(
                            type="SphericalFourierNeuralOperatorNet",
                            config={"scale_factor": 1, "embed_dim": 1, "num_layers": 1},
                        ),
                        in_names=atmos_in,
                        out_names=atmos_out,
                        normalization=trivial_network_and_loss_normalization(
                            ["a_sfc_temp"]
                        ),
                        ocean=OceanConfig(
                            surface_temperature_name="a_sfc_temp",
                            ocean_fraction_name="frac",
                        ),
                    ),
                ),
            ),
        ),
    )
    ocean_in = inputs.ocean_in + ["o_sfc_temp"]
    ocean_out = inputs.ocean_out + ["o_sfc_temp"]
    ocean = ComponentConfig(
        timedelta="12h",
        stepper=StepperConfig(
            step=StepSelector(
                type="single_module",
                config=dataclasses.asdict(
                    SingleModuleStepConfig(
                        builder=ModuleSelector(
                            type="SphericalFourierNeuralOperatorNet",
                            config={"scale_factor": 1, "embed_dim": 1, "num_layers": 1},
                        ),
                        in_names=ocean_in,
                        out_names=ocean_out,
                        next_step_forcing_names=expectations.atmos_to_ocean_forcings,
                        normalization=trivial_network_and_loss_normalization(
                            ["o_sfc_temp"]
                        ),
                    ),
                ),
            ),
        ),
    )
    config = CoupledStepperConfig(
        atmosphere=atmosphere, ocean=ocean, sst_name="o_sfc_temp"
    )
    assert sorted(config.atmosphere_forcing_exogenous_names) == sorted(
        expectations.atmos_exog
        + [
            "frac",
        ]
    )
    assert sorted(config.atmosphere_to_ocean_forcing_names) == sorted(
        expectations.atmos_to_ocean_forcings
    )
    assert sorted(config.ocean_forcing_exogenous_names) == sorted(
        expectations.ocean_exog
    )
    assert sorted(config.ocean_to_atmosphere_forcing_names) == sorted(
        expectations.ocean_to_atmos_forcings + ["o_sfc_temp"]
    )
    assert sorted(config._all_ocean_names) == sorted(
        expectations.all_ocean + ["o_sfc_temp"]
    )
    assert sorted(config._all_atmosphere_names) == sorted(
        expectations.all_atmos
        + [
            "frac",
            "a_sfc_temp",
        ]
    )


def test_atmosphere_output_rename_couples_mismatched_names():
    atmosphere = ComponentConfig(
        timedelta="6h",
        stepper=StepperConfig(
            step=StepSelector(
                type="single_module",
                config=dataclasses.asdict(
                    SingleModuleStepConfig(
                        builder=ModuleSelector(
                            type="SphericalFourierNeuralOperatorNet",
                            config={"scale_factor": 1, "embed_dim": 1, "num_layers": 1},
                        ),
                        in_names=["a", "frac", "eastward_surface_stress"],
                        out_names=["a", "eastward_surface_stress"],
                        normalization=NetworkAndLossNormalizationConfig(
                            network=NormalizationConfig(
                                means={
                                    "a": 0.0,
                                    "frac": 0.0,
                                    "eastward_surface_stress": 0.0,
                                },
                                stds={
                                    "a": 1.0,
                                    "frac": 1.0,
                                    "eastward_surface_stress": 1.0,
                                },
                            ),
                        ),
                        ocean=OceanConfig(
                            surface_temperature_name="a",
                            ocean_fraction_name="frac",
                        ),
                    ),
                ),
            ),
        ),
    )
    ocean = ComponentConfig(
        timedelta="12h",
        stepper=StepperConfig(
            step=StepSelector(
                type="single_module",
                config=dataclasses.asdict(
                    SingleModuleStepConfig(
                        builder=ModuleSelector(
                            type="SphericalFourierNeuralOperatorNet",
                            config={"scale_factor": 1, "embed_dim": 1, "num_layers": 1},
                        ),
                        in_names=["sst", "eastward_surface_wind_stress"],
                        out_names=["sst"],
                        next_step_forcing_names=["eastward_surface_wind_stress"],
                        normalization=NetworkAndLossNormalizationConfig(
                            network=NormalizationConfig(
                                means={
                                    "sst": 0.0,
                                    "eastward_surface_wind_stress": 0.0,
                                },
                                stds={
                                    "sst": 1.0,
                                    "eastward_surface_wind_stress": 1.0,
                                },
                            ),
                        ),
                    ),
                ),
            ),
        ),
    )
    config = CoupledStepperConfig(
        atmosphere=atmosphere,
        ocean=ocean,
        sst_name="sst",
        atmosphere_output_rename={
            "eastward_surface_wind_stress": "eastward_surface_stress",
        },
    )
    assert config.atmosphere_to_ocean_forcing_names == ["eastward_surface_wind_stress"]
    assert "eastward_surface_wind_stress" not in config.ocean_forcing_exogenous_names
    assert (
        config.atmosphere_output_name_for_ocean_forcing("eastward_surface_wind_stress")
        == "eastward_surface_stress"
    )
    # scale: default 1, a configured factor is returned, bad keys / factors raise
    assert (
        config.atmosphere_output_scale_for_ocean_forcing("eastward_surface_wind_stress")
        == 1.0
    )
    scaled = CoupledStepperConfig(
        atmosphere=atmosphere,
        ocean=ocean,
        sst_name="sst",
        atmosphere_output_rename={
            "eastward_surface_wind_stress": "eastward_surface_stress",
        },
        atmosphere_output_scale={"eastward_surface_wind_stress": -1.0},
    )
    assert (
        scaled.atmosphere_output_scale_for_ocean_forcing("eastward_surface_wind_stress")
        == -1.0
    )
    for bad in ({"sst": -1.0}, {"eastward_surface_wind_stress": 0.0}):
        with pytest.raises(ValueError, match="atmosphere_output_scale"):
            CoupledStepperConfig(
                atmosphere=atmosphere,
                ocean=ocean,
                sst_name="sst",
                atmosphere_output_rename={
                    "eastward_surface_wind_stress": "eastward_surface_stress",
                },
                atmosphere_output_scale=bad,
            )


@pytest.mark.parametrize(
    "inputs, expectations",
    FORCING_TEST_PARAMS,
)
def test_config_names_diff_sfc_temp_names(inputs, expectations):
    # atmosphere and ocean have different surface temperature name
    atmos_in = inputs.atmos_in + ["atmos_surface_temp", "frac"]
    atmos_out = inputs.atmos_out + ["atmos_surface_temp"]
    atmosphere = ComponentConfig(
        timedelta="6h",
        stepper=StepperConfig(
            step=StepSelector(
                type="single_module",
                config=dataclasses.asdict(
                    SingleModuleStepConfig(
                        builder=ModuleSelector(
                            type="SphericalFourierNeuralOperatorNet",
                            config={"scale_factor": 1, "embed_dim": 1, "num_layers": 1},
                        ),
                        in_names=atmos_in,
                        out_names=atmos_out,
                        normalization=trivial_network_and_loss_normalization(
                            ["atmos_surface_temp"]
                        ),
                        ocean=OceanConfig(
                            surface_temperature_name="atmos_surface_temp",
                            ocean_fraction_name="frac",
                        ),
                    ),
                ),
            ),
        ),
    )
    ocean_in = inputs.ocean_in + ["ocean_surface_temp"]
    ocean_out = inputs.ocean_out + ["ocean_surface_temp"]
    ocean = ComponentConfig(
        timedelta="12h",
        stepper=StepperConfig(
            step=StepSelector(
                type="single_module",
                config=dataclasses.asdict(
                    SingleModuleStepConfig(
                        builder=ModuleSelector(
                            type="SphericalFourierNeuralOperatorNet",
                            config={"scale_factor": 1, "embed_dim": 1, "num_layers": 1},
                        ),
                        in_names=ocean_in,
                        out_names=ocean_out,
                        next_step_forcing_names=expectations.atmos_to_ocean_forcings,
                        normalization=trivial_network_and_loss_normalization(
                            ["ocean_surface_temp"]
                        ),
                    ),
                ),
            ),
        ),
    )
    config = CoupledStepperConfig(
        atmosphere=atmosphere, ocean=ocean, sst_name="ocean_surface_temp"
    )
    assert sorted(config.atmosphere_forcing_exogenous_names) == sorted(
        expectations.atmos_exog + ["frac"]
    )
    assert sorted(config.atmosphere_to_ocean_forcing_names) == sorted(
        expectations.atmos_to_ocean_forcings
    )
    assert sorted(config.ocean_forcing_exogenous_names) == sorted(
        expectations.ocean_exog
    )
    assert sorted(config.ocean_to_atmosphere_forcing_names) == sorted(
        expectations.ocean_to_atmos_forcings + ["ocean_surface_temp"]
    )
    assert sorted(config._all_ocean_names) == sorted(
        expectations.all_ocean + ["ocean_surface_temp"]
    )
    assert sorted(config._all_atmosphere_names) == sorted(
        expectations.all_atmos
        + [
            "frac",
            "atmos_surface_temp",
        ]
    )


@pytest.mark.parametrize(
    "timedelta_atmos, timedelta_ocean, expected_n_inner_steps",
    [
        ("6h", "5D", 20),
        ("0.25 days", "1 w", 28),
    ],
)
def test_config_n_inner_steps(timedelta_atmos, timedelta_ocean, expected_n_inner_steps):
    atmosphere = ComponentConfig(
        timedelta=timedelta_atmos,
        stepper=ATMOS_STEPPER_CONFIG,
    )
    ocean = ComponentConfig(
        timedelta=timedelta_ocean,
        stepper=OCEAN_STEPPER_CONFIG,
    )
    config = CoupledStepperConfig(atmosphere=atmosphere, ocean=ocean)
    assert config.n_inner_steps == expected_n_inner_steps


def _stepper_config_with_extra_in_names(base: StepperConfig, extra_in_names: list[str]):
    step = base.step
    config = copy.deepcopy(step.config)
    config["in_names"] = list(config["in_names"]) + extra_in_names
    norm = config["normalization"]["network"]
    for name in extra_in_names:
        norm["means"][name] = 0.0
        norm["stds"][name] = 1.0
    return StepperConfig(step=StepSelector(type=step.type, config=config))


def test_all_names_includes_shared_forcing_in_both_components():
    atmosphere = ComponentConfig(
        timedelta="6h",
        stepper=_stepper_config_with_extra_in_names(
            ATMOS_STEPPER_CONFIG, ["land_fraction"]
        ),
    )
    ocean = ComponentConfig(
        timedelta="5D",
        stepper=_stepper_config_with_extra_in_names(
            OCEAN_STEPPER_CONFIG, ["land_fraction"]
        ),
    )
    config = CoupledStepperConfig(atmosphere=atmosphere, ocean=ocean)
    names = config.all_names
    assert "land_fraction" in names.ocean
    assert "land_fraction" in names.atmosphere


def test_config_init_atmos_stepper_missing_ocean_error():
    # atmosphere is required to have stepper.ocean attribute
    atmosphere = ComponentConfig(
        timedelta="6h",
        stepper=OCEAN_STEPPER_CONFIG,
    )
    ocean = ComponentConfig(
        timedelta="1h",
        stepper=OCEAN_STEPPER_CONFIG,
    )

    with pytest.raises(
        ValueError, match=r".* atmosphere stepper 'ocean' config is missing .*"
    ):
        _ = CoupledStepperConfig(atmosphere=atmosphere, ocean=ocean)


def test_config_init_atmos_stepper_with_slab_ocean_error():
    # atmosphere is required to have stepper.ocean attribute
    atmosphere = ComponentConfig(
        timedelta="6h",
        stepper=StepperConfig(
            step=StepSelector(
                type="single_module",
                config=dataclasses.asdict(
                    SingleModuleStepConfig(
                        builder=ModuleSelector(
                            type="SphericalFourierNeuralOperatorNet",
                            config={"scale_factor": 1, "embed_dim": 1, "num_layers": 1},
                        ),
                        in_names=["a", "f"],
                        out_names=["a"],
                        normalization=trivial_network_and_loss_normalization(
                            ["a", "f"]
                        ),
                        ocean=OceanConfig(
                            surface_temperature_name="a",
                            ocean_fraction_name="f",
                            slab=SlabOceanConfig(
                                mixed_layer_depth_name="mixed_layer_depth",
                                q_flux_name="q_flux",
                            ),
                        ),
                    ),
                ),
            ),
        ),
    )
    ocean = ComponentConfig(
        timedelta="1h",
        stepper=OCEAN_STEPPER_CONFIG,
    )

    with pytest.raises(
        ValueError,
        match="atmosphere stepper 'ocean' config cannot use 'slab'",
    ):
        _ = CoupledStepperConfig(atmosphere=atmosphere, ocean=ocean)


def test_config_init_timedelta_comparison_error():
    # atmosphere timedelta > ocean timedelta raises error
    atmosphere = ComponentConfig(
        timedelta="6h",
        stepper=ATMOS_STEPPER_CONFIG,
    )
    ocean = ComponentConfig(
        timedelta="1h",
        stepper=OCEAN_STEPPER_CONFIG,
    )

    with pytest.raises(
        ValueError, match=r"Atmosphere timedelta must not be larger than ocean's."
    ):
        _ = CoupledStepperConfig(atmosphere=atmosphere, ocean=ocean)


def test_config_init_incompatible_timedelta_error():
    # ocean timestep % atmosphere timestep != 0 raises error
    atmosphere = ComponentConfig(
        timedelta="2h",
        stepper=ATMOS_STEPPER_CONFIG,
    )
    ocean = ComponentConfig(
        timedelta="5h",
        stepper=OCEAN_STEPPER_CONFIG,
    )
    with pytest.raises(
        ValueError, match="Ocean timedelta must be a multiple of the atmosphere's."
    ):
        _ = CoupledStepperConfig(atmosphere=atmosphere, ocean=ocean)


def test_config_missing_next_step_forcings_error():
    # ocean stepper config with input names overlapping with atmosphere output
    # names but missing next_step_forcing_names raises error
    atmosphere = ComponentConfig(
        timedelta="6h",
        stepper=ATMOS_STEPPER_CONFIG,
    )
    ocean = ComponentConfig(
        timedelta="5D",
        stepper=StepperConfig(
            step=StepSelector(
                type="single_module",
                config=dataclasses.asdict(
                    SingleModuleStepConfig(
                        builder=ModuleSelector(
                            type="SphericalFourierNeuralOperatorNet",
                            config={"scale_factor": 1, "embed_dim": 1, "num_layers": 1},
                        ),
                        in_names=["sst", "a", "b"],
                        out_names=["sst"],
                        next_step_forcing_names=["b"],
                        normalization=trivial_network_and_loss_normalization(
                            ["sst", "a", "b"]
                        ),
                    ),
                ),
            ),
        ),
    )
    with pytest.raises(ValueError, match=r".* next_step_forcing_names: \['a'\]\."):
        _ = CoupledStepperConfig(atmosphere=atmosphere, ocean=ocean)


def test_config_ocean_diag_to_atmos_forcing_error():
    atmosphere = ComponentConfig(
        timedelta="6h",
        stepper=StepperConfig(
            step=StepSelector(
                type="single_module",
                config=dataclasses.asdict(
                    SingleModuleStepConfig(
                        builder=ModuleSelector(
                            type="SphericalFourierNeuralOperatorNet",
                            config={"scale_factor": 1, "embed_dim": 1, "num_layers": 1},
                        ),
                        in_names=["a_sfc", "o_diag", "o_frac"],
                        out_names=["a_sfc", "a_diag"],
                        normalization=trivial_network_and_loss_normalization(
                            ["a_sfc", "a_diag"]
                        ),
                        ocean=OceanConfig(
                            surface_temperature_name="a_sfc",
                            ocean_fraction_name="o_frac",
                        ),
                    ),
                ),
            ),
        ),
    )
    ocean = ComponentConfig(
        timedelta="5D",
        stepper=StepperConfig(
            step=StepSelector(
                type="single_module",
                config=dataclasses.asdict(
                    SingleModuleStepConfig(
                        builder=ModuleSelector(
                            type="SphericalFourierNeuralOperatorNet",
                            config={"scale_factor": 1, "embed_dim": 1, "num_layers": 1},
                        ),
                        in_names=["sst", "a_diag"],
                        out_names=["sst", "o_diag"],
                        next_step_forcing_names=["a_diag"],
                        normalization=trivial_network_and_loss_normalization(
                            ["sst", "a_diag"]
                        ),
                    ),
                ),
            ),
        ),
    )
    with pytest.raises(
        ValueError,
        match=r"CoupledStepper only supports ocean prognostic.*\['o_diag'\]\.",
    ):
        _ = CoupledStepperConfig(atmosphere=atmosphere, ocean=ocean)


def test_config_parameter_init_error():
    mock_param_init = Mock()
    mock_param_init.weights_path = "ckpt.pt"
    with pytest.raises(
        ValueError,
        match="CoupledParameterInitConfig.checkpoint_path",
    ):
        _ = CoupledTrainStepperConfig(
            n_coupled_steps=1,
            ocean=ComponentTrainingConfig(
                loss=StepLossConfig(type="MSE"),
                parameter_init=mock_param_init,
            ),
            atmosphere=ComponentTrainingConfig(
                loss=StepLossConfig(type="MSE"),
                parameter_init=mock_param_init,
            ),
            parameter_init=CoupledParameterInitConfig(checkpoint_path="ckpt.pt"),
        )


def test_component_n_steps_max_default_is_unbounded():
    config = CoupledTrainStepperConfig(
        n_coupled_steps=1,
        ocean=ComponentTrainingConfig(loss=StepLossConfig(type="MSE")),
        atmosphere=ComponentTrainingConfig(loss=StepLossConfig(type="MSE")),
    )
    assert config.component_n_steps_max.ocean is None
    assert config.component_n_steps_max.atmosphere is None


def test_component_n_steps_max_with_explicit_int_and_sampler():
    from fme.ace.stepper.time_length_probabilities import (
        TimeLengthProbabilities,
        TimeLengthProbability,
    )

    sampler = TimeLengthProbabilities(
        outcomes=[
            TimeLengthProbability(steps=2, probability=0.5),
            TimeLengthProbability(steps=4, probability=0.5),
        ]
    )
    config = CoupledTrainStepperConfig(
        n_coupled_steps=4,
        ocean=ComponentTrainingConfig(
            loss=StepLossConfig(type="MSE"),
            n_steps=3,
        ),
        atmosphere=ComponentTrainingConfig(
            loss=StepLossConfig(type="MSE"),
            n_steps=sampler,
        ),
    )
    assert config.component_n_steps_max.ocean == 3
    assert config.component_n_steps_max.atmosphere == 4


OCN_FRAC = CoupledOceanFractionConfig(
    sea_ice_fraction_name="sea_ice_fraction",
    land_fraction_name="land_fraction",
)

OCN_FRAC_OSIC = CoupledOceanFractionConfig(
    sea_ice_fraction_name="ocean_sea_ice_fraction",
    land_fraction_name="land_fraction",
    sea_ice_fraction_name_in_atmosphere="sea_ice_fraction",
)


def test_coupled_ocean_fraction_config_uses_configured_land_fraction_name():
    config = CoupledOceanFractionConfig(
        sea_ice_fraction_name="ocean_sea_ice_fraction",
        land_fraction_name="LANDFRAC",
        sea_ice_fraction_name_in_atmosphere="ICEFRAC",
    )
    land_fraction = torch.tensor([0.2])
    ocean_sea_ice_fraction = torch.tensor([0.5])

    ocean_data = config.build_ocean_data(
        forcings_from_ocean={"ocean_sea_ice_fraction": ocean_sea_ice_fraction},
        atmos_forcing_data={"LANDFRAC": land_fraction},
    )

    torch.testing.assert_close(ocean_data.land_fraction, land_fraction)
    torch.testing.assert_close(
        ocean_data.sea_ice_fraction,
        ocean_sea_ice_fraction * (1 - land_fraction),
    )
    torch.testing.assert_close(
        ocean_data.ocean_fraction,
        1 - land_fraction - ocean_sea_ice_fraction * (1 - land_fraction),
    )


def test_coupled_ocean_fraction_config_requires_registered_sea_ice_fraction_name():
    with pytest.raises(
        ValueError,
        match=(
            "CoupledOceanFractionConfig expected ICEFRAC to be registered "
            "in OCEAN_FIELD_NAME_PREFIXES"
        ),
    ):
        CoupledOceanFractionConfig(
            sea_ice_fraction_name="ICEFRAC",
            land_fraction_name="LANDFRAC",
        )


# Shared parametrization data for testing various data requirements
DATA_REQUIREMENTS_TEST_CASES = [
    pytest.param(
        # atmosphere does not have sea ice input, ocean does not predict ocean fraction
        ForcingInputs(
            ["land_fraction", "ocean_frac", "sfc_temp"],
            ["sfc_temp", "a_diag"],
            ["deptho", "land_fraction", "sst", "a_diag"],
            ["sst"],
        ),
        None,
        {
            "atmos_forcing_exog": ["land_fraction", "ocean_frac"],
            "atmos_data_reqs": ["land_fraction", "ocean_frac", "sfc_temp", "a_diag"],
            "atmos_forcing_window": ["land_fraction", "ocean_frac"],
            "ocean_data_reqs": ["deptho", "sst"],
            "ocean_forcing_window": ["deptho"],  # no land_fraction
        },
        id="no_sea_ice-no_ocean_frac_pred",
    ),
    pytest.param(
        # atmosphere has sea ice input, ocean does not predict ocean fraction
        ForcingInputs(
            ["land_fraction", "ocean_frac", "sfc_temp", "sea_ice_fraction"],
            ["sfc_temp", "a_diag"],
            ["deptho", "land_fraction", "sst", "a_diag"],
            ["sst"],
        ),
        None,
        {
            "atmos_forcing_exog": ["sea_ice_fraction", "land_fraction", "ocean_frac"],
            "atmos_data_reqs": [
                "sea_ice_fraction",
                "land_fraction",
                "ocean_frac",
                "sfc_temp",
                "a_diag",
            ],
            "atmos_forcing_window": ["sea_ice_fraction", "land_fraction", "ocean_frac"],
            "ocean_data_reqs": ["deptho", "sst"],
            "ocean_forcing_window": ["deptho"],  # no land_fraction
        },
        id="with_sea_ice-no_ocean_frac_pred",
    ),
    pytest.param(
        # atmosphere has sea ice input, ocean predicts same sea ice name
        ForcingInputs(
            [
                "land_fraction",
                "ocean_frac",
                "sfc_temp",
                "_".join(
                    ["sea_ice", "fraction"]
                ),  # trick to catch str `is` identity comparison bug
            ],
            ["sfc_temp", "a_diag"],
            [
                "deptho",
                "land_fraction",
                "sst",
                "a_diag",
                "sea_ice_fraction",
            ],
            ["sst", "sea_ice_fraction"],
        ),
        OCN_FRAC,
        {
            "atmos_forcing_exog": ["land_fraction"],
            "atmos_data_reqs": ["land_fraction", "sfc_temp", "a_diag"],
            "atmos_forcing_window": [
                "land_fraction"
            ],  # no ocean_frac or sea_ice_fraction
            "ocean_data_reqs": [
                "deptho",
                "land_fraction",
                "sst",
                "sea_ice_fraction",
            ],
            "ocean_forcing_window": ["deptho"],  # no land_fraction
        },
        id="with_sea_ice-ocean_frac_pred_same_name",
    ),
    pytest.param(
        # atmosphere has sea ice input, ocean predicts a different sea ice name
        ForcingInputs(
            [
                "land_fraction",
                "ocean_frac",
                "sfc_temp",
                "_".join(
                    ["sea_ice", "fraction"]
                ),  # trick to catch str `is` identity comparison bug
            ],
            ["sfc_temp", "a_diag"],
            [
                "deptho",
                "land_fraction",
                "sst",
                "a_diag",
                "ocean_sea_ice_fraction",
            ],
            ["sst", "ocean_sea_ice_fraction"],
        ),
        OCN_FRAC_OSIC,
        {
            "atmos_forcing_exog": ["land_fraction"],
            "atmos_data_reqs": ["land_fraction", "sfc_temp", "a_diag"],
            "atmos_forcing_window": [
                "land_fraction"
            ],  # no ocean_frac or sea_ice_fraction
            "ocean_data_reqs": [
                "deptho",
                "land_fraction",
                "sst",
                "ocean_sea_ice_fraction",
            ],
            "ocean_forcing_window": ["deptho"],  # no land_fraction
        },
        id="with_sea_ice-ocean_frac_pred_different_name",
    ),
]


def create_config_for_data_requirements_test(in_out_names, ocean_fraction_prediction):
    """Helper to create stepper config for data requirements tests."""
    return get_stepper_config(
        ocean_in_names=in_out_names.ocean_in,
        ocean_out_names=in_out_names.ocean_out,
        atmosphere_in_names=in_out_names.atmos_in,
        atmosphere_out_names=in_out_names.atmos_out,
        sst_name_in_ocean_data="sst",
        sfc_temp_name_in_atmosphere_data="sfc_temp",
        ocean_fraction_name="ocean_frac",
        ocean_fraction_prediction=ocean_fraction_prediction,
    )


@pytest.mark.parametrize(
    "in_out_names, ocean_fraction_prediction, expectations",
    DATA_REQUIREMENTS_TEST_CASES,
)
def test_config_atmosphere_forcing_exogenous_names(
    in_out_names, ocean_fraction_prediction, expectations
):
    config = create_config_for_data_requirements_test(
        in_out_names, ocean_fraction_prediction
    )
    assert sorted(config.atmosphere_forcing_exogenous_names) == sorted(
        expectations["atmos_forcing_exog"]
    )


@pytest.mark.parametrize(
    "in_out_names, ocean_fraction_prediction, expectations",
    DATA_REQUIREMENTS_TEST_CASES,
)
def test_data_requirements_names(in_out_names, ocean_fraction_prediction, expectations):
    config = create_config_for_data_requirements_test(
        in_out_names, ocean_fraction_prediction
    )

    ocean_reqs = config._get_ocean_data_requirements(1)
    assert sorted(ocean_reqs.names) == sorted(expectations["ocean_data_reqs"])

    atmos_reqs = config._get_atmosphere_data_requirements(1)
    assert sorted(atmos_reqs.names) == sorted(expectations["atmos_data_reqs"])

    if ocean_fraction_prediction is not None:
        assert config.ocean_fraction_name not in atmos_reqs.names


@pytest.mark.parametrize(
    "in_out_names, ocean_fraction_prediction, expectations",
    DATA_REQUIREMENTS_TEST_CASES,
)
def test_forcing_window_data_requirements_names(
    in_out_names, ocean_fraction_prediction, expectations
):
    config = create_config_for_data_requirements_test(
        in_out_names, ocean_fraction_prediction
    )

    requirements = config.get_forcing_window_data_requirements(1)

    ocean_reqs = requirements.ocean_requirements
    assert sorted(ocean_reqs.names) == sorted(expectations["ocean_forcing_window"])

    atmos_reqs = requirements.atmosphere_requirements
    assert sorted(atmos_reqs.names) == sorted(expectations["atmos_forcing_window"])


@pytest.mark.parametrize(
    "in_out_names, ocean_fraction_prediction, expectations",
    DATA_REQUIREMENTS_TEST_CASES,
)
def test_get_train_window_data_requirements_name_partition(
    in_out_names, ocean_fraction_prediction, expectations
):
    """Atmosphere target + forcing names partition all_names.atmosphere
    exactly: their union equals all_names.atmosphere and they are disjoint.
    """
    stepper_config = create_config_for_data_requirements_test(
        in_out_names, ocean_fraction_prediction
    )
    train_config = CoupledTrainStepperConfig(
        n_coupled_steps=1,
        ocean=ComponentTrainingConfig(loss=StepLossConfig(type="MSE")),
        atmosphere=ComponentTrainingConfig(
            loss=StepLossConfig(type="MSE"),
            n_steps=1,
        ),
    )
    requirements = train_config.get_train_window_data_requirements(stepper_config)

    target_names = set(requirements.atmosphere_target_requirements.names)
    forcing_names = set(requirements.atmosphere_forcing_requirements.names)

    # disjoint
    assert target_names.isdisjoint(forcing_names)
    # union equals all_names.atmosphere
    assert target_names.union(forcing_names) == set(stepper_config.all_names.atmosphere)
    # forcing names match the atmosphere_forcing_exogenous_names
    assert forcing_names == set(stepper_config.atmosphere_forcing_exogenous_names)


def test_get_train_window_data_requirements_bounded_atmos_n_steps():
    """Short horizon = atmos n_steps_max + 1; long horizon spans the full
    rollout."""
    n_coupled_steps = 4
    atmos_n_steps_max = 5
    stepper_config = create_config_for_data_requirements_test(
        DATA_REQUIREMENTS_TEST_CASES[0].values[0],  # use first case's ForcingInputs
        DATA_REQUIREMENTS_TEST_CASES[0].values[1],
    )
    train_config = CoupledTrainStepperConfig(
        n_coupled_steps=n_coupled_steps,
        ocean=ComponentTrainingConfig(loss=StepLossConfig(type="MSE")),
        atmosphere=ComponentTrainingConfig(
            loss=StepLossConfig(type="MSE"),
            n_steps=atmos_n_steps_max,
        ),
    )
    requirements = train_config.get_train_window_data_requirements(stepper_config)

    long_n = n_coupled_steps * stepper_config.n_inner_steps + 1
    assert (
        requirements.atmosphere_forcing_requirements.n_timesteps == long_n
    ), "forcing horizon should span full atmosphere rollout"
    assert (
        requirements.atmosphere_target_requirements.n_timesteps == atmos_n_steps_max + 1
    ), "target horizon should be n_steps_max + 1 (for the IC)"
    assert requirements.ocean_requirements.n_timesteps == n_coupled_steps + 1


def test_get_train_window_data_requirements_unbounded_falls_back_to_long():
    """When atmos n_steps_max is None (unbounded), the target horizon collapses
    to the long horizon, recovering the previous full-load behavior."""
    n_coupled_steps = 4
    stepper_config = create_config_for_data_requirements_test(
        DATA_REQUIREMENTS_TEST_CASES[0].values[0],
        DATA_REQUIREMENTS_TEST_CASES[0].values[1],
    )
    train_config = CoupledTrainStepperConfig(
        n_coupled_steps=n_coupled_steps,
        ocean=ComponentTrainingConfig(loss=StepLossConfig(type="MSE")),
        atmosphere=ComponentTrainingConfig(loss=StepLossConfig(type="MSE")),
    )
    assert train_config.component_n_steps_max.atmosphere is None

    requirements = train_config.get_train_window_data_requirements(stepper_config)

    long_n = n_coupled_steps * stepper_config.n_inner_steps + 1
    assert requirements.atmosphere_target_requirements.n_timesteps == long_n
    assert requirements.atmosphere_forcing_requirements.n_timesteps == long_n


def test_get_train_window_data_requirements_zero_atmos_n_steps():
    """When the atmosphere loss is null (n_steps=0), short horizon = 1
    (just the IC)."""
    n_coupled_steps = 4
    stepper_config = create_config_for_data_requirements_test(
        DATA_REQUIREMENTS_TEST_CASES[0].values[0],
        DATA_REQUIREMENTS_TEST_CASES[0].values[1],
    )
    train_config = CoupledTrainStepperConfig(
        n_coupled_steps=n_coupled_steps,
        ocean=ComponentTrainingConfig(
            loss=StepLossConfig(type="MSE"),
            n_steps=1,
        ),
        atmosphere=ComponentTrainingConfig(
            loss=StepLossConfig(type="MSE"),
            n_steps=0,
        ),
    )
    requirements = train_config.get_train_window_data_requirements(stepper_config)
    assert requirements.atmosphere_target_requirements.n_timesteps == 1


def test_train_on_batch_invariant_to_target_nan_padding_beyond_loss_horizon():
    """End-to-end: NaN-padding atmosphere target variables beyond the loss
    horizon does not change the optimized-step losses or the model outputs.

    This validates the safety property that allows the new short-horizon
    atmosphere target loading: trailing NaNs in atmosphere target variables
    are never consumed by the loss (skipped for non-optimized steps) or the
    forward pass (forcings come from a disjoint variable set).
    """
    torch.manual_seed(0)
    n_coupled_steps = 2
    n_forward_times_ocean = n_coupled_steps
    n_forward_times_atmosphere = 4  # n_inner_steps = 2
    atmos_n_steps_max = 2  # short horizon = 3 (IC + 2 steps); long horizon = 5

    stepper, coupled_data, stepper_config, dataset_info = get_stepper_and_batch(
        ocean_in_names=["sst", "mask_0"],
        ocean_out_names=["sst"],
        atmosphere_in_names=["surface_temperature", "ocean_fraction"],
        atmosphere_out_names=["surface_temperature"],
        n_forward_times_ocean=n_forward_times_ocean,
        n_forward_times_atmosphere=n_forward_times_atmosphere,
        n_samples=2,
    )
    train_stepper_config = CoupledTrainStepperConfig(
        n_coupled_steps=n_coupled_steps,
        ocean=ComponentTrainingConfig(loss=StepLossConfig(type="MSE")),
        atmosphere=ComponentTrainingConfig(
            loss=StepLossConfig(type="MSE"),
            n_steps=atmos_n_steps_max,
        ),
    )
    full_train_stepper = train_stepper_config.get_train_stepper(
        stepper_config, dataset_info
    )

    # Reference: run on the un-padded batch
    full_result = full_train_stepper.train_on_batch(
        data=coupled_data.data,
        optimization=NullOptimization(),
    )

    # Construct the NaN-padded batch by mimicking what TimePaddedMergedDataset
    # would produce: for each atmosphere target variable, replace timesteps
    # beyond the short horizon (atmos_n_steps_max + 1 IC-inclusive) with NaN.
    target_var_names = set(stepper_config.all_names.atmosphere) - set(
        stepper_config.atmosphere_forcing_exogenous_names
    )
    padded_atmos_data_dict = {}
    short_n = atmos_n_steps_max + 1  # +1 for the IC
    for name, tensor in coupled_data.data.atmosphere_data.data.items():
        new_tensor = tensor.clone()
        if name in target_var_names:
            # tensor shape is (sample, time, lat, lon); time is axis 1
            new_tensor[:, short_n:] = float("nan")
        padded_atmos_data_dict[name] = new_tensor
    padded_atmos_data = BatchData.new_on_device(
        data=padded_atmos_data_dict,
        time=coupled_data.data.atmosphere_data.time,
        labels=coupled_data.data.atmosphere_data.labels,
        horizontal_dims=list(coupled_data.data.atmosphere_data.horizontal_dims),
    )
    padded_data = CoupledBatchData(
        ocean_data=coupled_data.data.ocean_data,
        atmosphere_data=padded_atmos_data,
    )

    padded_result = full_train_stepper.train_on_batch(
        data=padded_data, optimization=NullOptimization()
    )

    # The total loss is summed over only the optimized steps, so it must match.
    torch.testing.assert_close(
        full_result.total_metrics["loss"], padded_result.total_metrics["loss"]
    )
    # Atmosphere per-step optimized losses must match exactly.
    for step in range(atmos_n_steps_max):
        key = f"loss/atmosphere_step_{step}"
        assert key in full_result.atmosphere.metrics
        assert key in padded_result.atmosphere.metrics
        torch.testing.assert_close(
            full_result.atmosphere.metrics[key],
            padded_result.atmosphere.metrics[key],
        )
    # Ocean losses must match (ocean targets aren't padded).
    for key in full_result.ocean.metrics:
        torch.testing.assert_close(
            full_result.ocean.metrics[key], padded_result.ocean.metrics[key]
        )
    # Generated atmosphere outputs must be identical: the forward pass does
    # not depend on any padded atmosphere target values.
    for name in full_result.atmosphere.gen_data:
        torch.testing.assert_close(
            full_result.atmosphere.gen_data[name],
            padded_result.atmosphere.gen_data[name],
        )


def test_get_train_window_data_requirements_with_sampler():
    """When n_steps is a TimeLengthProbabilities sampler, the short horizon
    uses the sampler's max."""
    from fme.ace.stepper.time_length_probabilities import (
        TimeLengthProbabilities,
        TimeLengthProbability,
    )

    sampler = TimeLengthProbabilities(
        outcomes=[
            TimeLengthProbability(steps=2, probability=0.3),
            TimeLengthProbability(steps=7, probability=0.7),
        ]
    )
    n_coupled_steps = 4
    stepper_config = create_config_for_data_requirements_test(
        DATA_REQUIREMENTS_TEST_CASES[0].values[0],
        DATA_REQUIREMENTS_TEST_CASES[0].values[1],
    )
    train_config = CoupledTrainStepperConfig(
        n_coupled_steps=n_coupled_steps,
        ocean=ComponentTrainingConfig(loss=StepLossConfig(type="MSE")),
        atmosphere=ComponentTrainingConfig(
            loss=StepLossConfig(type="MSE"),
            n_steps=sampler,
        ),
    )
    requirements = train_config.get_train_window_data_requirements(stepper_config)
    assert requirements.atmosphere_target_requirements.n_timesteps == 7 + 1


SphericalData = namedtuple(
    "SphericalData",
    [
        "data",
        "horizontal_coord",
        "vertical_coord",
    ],
)


def get_data(
    names: Iterable[str], n_samples, n_time, realm: Literal["atmosphere", "ocean"]
) -> SphericalData:
    data = get_batch_data(
        names,
        n_samples,
        n_time,
        img_shape=(N_LAT, N_LON),
        horizontal_dims=["lat", "lon"],
    )
    lats = torch.linspace(-89.5, 89.5, N_LAT)
    horizontal_coords = LatLonCoordinates(lat=lats, lon=torch.linspace(0, 360, N_LON))
    vertical_coord: VerticalCoordinate
    if realm == "atmosphere":
        ak, bk = torch.arange(NZ), torch.arange(NZ)
        vertical_coord = HybridSigmaPressureCoordinate(ak, bk).to(fme.get_device())
    elif realm == "ocean":
        vertical_coord = DepthCoordinate(
            torch.arange(NZ), torch.ones(N_LAT, N_LON, NZ - 1)
        ).to(fme.get_device())
    return SphericalData(data, horizontal_coords, vertical_coord)


def get_coupled_data(
    ocean_names: list[str],
    atmosphere_names: list[str],
    n_forward_times_ocean: int,
    n_forward_times_atmosphere: int,
    n_samples: int,
) -> SphericalData:
    ocean_data = get_data(ocean_names, n_samples, n_forward_times_ocean + 1, "ocean")
    atmos_data = get_data(
        atmosphere_names, n_samples, n_forward_times_atmosphere + 1, "atmosphere"
    )
    data = CoupledBatchData(ocean_data=ocean_data.data, atmosphere_data=atmos_data.data)
    nz = len(atmos_data.vertical_coord)
    assert nz == NZ, f"expected 7 interfaces in mock data vertical coord but got {nz}"
    return SphericalData(
        data,
        CoupledHorizontalCoordinates(
            ocean_data.horizontal_coord, atmos_data.horizontal_coord
        ),
        CoupledVerticalCoordinate(
            ocean=ocean_data.vertical_coord, atmosphere=atmos_data.vertical_coord
        ),
    )


# default atmosphere module
class AddOne(torch.nn.Module):
    def forward(self, x):
        return x + 1


# default ocean module
class TimesTwo(torch.nn.Module):
    def forward(self, x):
        return 2 * x


class AddOneWithNoise(torch.nn.Module):
    """``AddOne`` plus a standard-normal draw made through ``fme.core.rand``.

    Stands in for a trained stochastic module such as ``NoiseConditionedSFNO``
    in tests that need seeding to have an observable effect.
    """

    def forward(self, x):
        return x + 1 + randn_like(x)


def get_stepper_config(
    ocean_in_names: list[str],
    ocean_out_names: list[str],
    atmosphere_in_names: list[str],
    atmosphere_out_names: list[str],
    sst_name_in_ocean_data: str = "sst",
    sfc_temp_name_in_atmosphere_data: str = "surface_temperature",
    ocean_fraction_name: str = "ocean_fraction",
    ocean_builder: ModuleSelector | None = None,
    atmosphere_builder: ModuleSelector | None = None,
    ocean_timedelta: str = OCEAN_TIMEDELTA,
    atmosphere_timedelta: str = ATMOS_TIMEDELTA,
    ocean_fraction_prediction: CoupledOceanFractionConfig | None = None,
    ocean_prescribed_prognostic_names: list[str] | None = None,
    atmosphere_prescribed_prognostic_names: list[str] | None = None,
    atmosphere_input_dropout: VariableMaskingConfig | None = None,
    ocean_corrector: CorrectorSelector | None = None,
    atmosphere_corrector: AtmosphereCorrectorConfig | CorrectorSelector | None = None,
):
    # CoupledStepper requires that both component datasets include prognostic
    # surface temperature variables and that the atmosphere data includes an
    # ocean fraction forcing variable
    assert sst_name_in_ocean_data in ocean_out_names  # may be output-only (diagnostic)
    assert sfc_temp_name_in_atmosphere_data in atmosphere_in_names
    assert sfc_temp_name_in_atmosphere_data in atmosphere_out_names
    assert ocean_fraction_name in atmosphere_in_names

    ocean_norm_names = set(ocean_in_names + ocean_out_names)
    atmos_norm_names = set(atmosphere_in_names + atmosphere_out_names)
    next_step_forcing_names = list(set(atmosphere_out_names) & set(ocean_in_names))

    if atmosphere_builder is None:
        atmosphere_builder = ModuleSelector(
            type="prebuilt", config={"module": AddOne()}
        )
    if ocean_builder is None:
        ocean_builder = ModuleSelector(type="prebuilt", config={"module": TimesTwo()})

    ocean_prescribed = list(ocean_prescribed_prognostic_names or [])
    atmosphere_prescribed = list(atmosphere_prescribed_prognostic_names or [])
    if ocean_corrector is None:
        ocean_corrector = CorrectorSelector("ocean_corrector", {})
    atmosphere_corrector_config: AtmosphereCorrectorConfig | CorrectorSelector
    if atmosphere_corrector is None:
        atmosphere_corrector_config = AtmosphereCorrectorConfig()
    else:
        atmosphere_corrector_config = atmosphere_corrector

    config = CoupledStepperConfig(
        atmosphere=ComponentConfig(
            timedelta=atmosphere_timedelta,
            stepper=StepperConfig(
                step=StepSelector(
                    type="single_module",
                    config=dataclasses.asdict(
                        SingleModuleStepConfig(
                            builder=atmosphere_builder,
                            in_names=atmosphere_in_names,
                            out_names=atmosphere_out_names,
                            prescribed_prognostic_names=atmosphere_prescribed,
                            normalization=trivial_network_and_loss_normalization(
                                atmos_norm_names
                            ),
                            ocean=OceanConfig(
                                surface_temperature_name=sfc_temp_name_in_atmosphere_data,
                                ocean_fraction_name=ocean_fraction_name,
                            ),
                            input_dropout=atmosphere_input_dropout,
                            corrector=atmosphere_corrector_config,
                        ),
                    ),
                ),
            ),
        ),
        ocean=ComponentConfig(
            timedelta=ocean_timedelta,
            stepper=StepperConfig(
                step=StepSelector(
                    type="single_module",
                    config=dataclasses.asdict(
                        SingleModuleStepConfig(
                            builder=ocean_builder,
                            in_names=ocean_in_names,
                            out_names=ocean_out_names,
                            next_step_forcing_names=next_step_forcing_names,
                            prescribed_prognostic_names=ocean_prescribed,
                            normalization=trivial_network_and_loss_normalization(
                                ocean_norm_names
                            ),
                            corrector=ocean_corrector,
                        ),
                    ),
                ),
            ),
        ),
        sst_name=sst_name_in_ocean_data,
        ocean_fraction_prediction=ocean_fraction_prediction,
    )
    return config


def get_stepper_and_batch(
    ocean_in_names: list[str],
    ocean_out_names: list[str],
    atmosphere_in_names: list[str],
    atmosphere_out_names: list[str],
    n_forward_times_ocean: int,
    n_forward_times_atmosphere: int,
    n_samples: int,
    sst_name_in_ocean_data: str = "sst",
    sfc_temp_name_in_atmosphere_data: str = "surface_temperature",
    ocean_fraction_name: str = "ocean_fraction",
    ocean_builder: ModuleSelector | None = None,
    atmosphere_builder: ModuleSelector | None = None,
    ocean_timedelta: str = OCEAN_TIMEDELTA,
    atmosphere_timedelta: str = ATMOS_TIMEDELTA,
    atmosphere_input_dropout: VariableMaskingConfig | None = None,
):
    all_ocean_names = set(ocean_in_names + ocean_out_names)
    all_atmos_names = set(atmosphere_in_names + atmosphere_out_names)

    # variables with larger ocean timestep
    ocean_names = list(all_ocean_names - set(atmosphere_out_names))
    # variables with smaller atmosphere timestep
    atmos_names = list(all_atmos_names - set(ocean_out_names))

    # get the dataset
    coupled_data = get_coupled_data(
        ocean_names,
        atmos_names,
        n_forward_times_ocean=n_forward_times_ocean,
        n_forward_times_atmosphere=n_forward_times_atmosphere,
        n_samples=n_samples,
    )

    config = get_stepper_config(
        ocean_in_names=ocean_in_names,
        ocean_out_names=ocean_out_names,
        atmosphere_in_names=atmosphere_in_names,
        atmosphere_out_names=atmosphere_out_names,
        sst_name_in_ocean_data=sst_name_in_ocean_data,
        sfc_temp_name_in_atmosphere_data=sfc_temp_name_in_atmosphere_data,
        ocean_fraction_name=ocean_fraction_name,
        ocean_builder=ocean_builder,
        atmosphere_builder=atmosphere_builder,
        # NOTE: these values don't actually matter here because they aren't used
        # when stepping the batch forward... if you need consistency between the
        # timedeltas and batch time dims then you should use
        # n_forward_times_atmosphere = 2 * n_forward_times_ocean
        ocean_timedelta=ocean_timedelta,
        atmosphere_timedelta=atmosphere_timedelta,
        atmosphere_input_dropout=atmosphere_input_dropout,
    )
    dataset_info = CoupledDatasetInfoBuilder(
        vcoord=coupled_data.vertical_coord
    ).dataset_info
    coupler = config.get_stepper(dataset_info)
    return coupler, coupled_data, config, dataset_info


def get_train_stepper_and_batch(
    train_stepper_config: CoupledTrainStepperConfig | None = None,
    **kwargs,
):
    """Build a CoupledTrainStepper and batch data for testing.

    Wraps get_stepper_and_batch to additionally construct a
    CoupledTrainStepperConfig (defaulting to MSE loss for both components)
    and return the resulting CoupledTrainStepper.

    Args:
        train_stepper_config: Optional custom train stepper config. If None,
            uses a default config with MSE loss for both ocean and atmosphere.
        **kwargs: Forwarded to get_stepper_and_batch.

    Returns:
        Tuple of (train_stepper, coupled_data, config, dataset_info).
    """
    _, coupled_data, config, dataset_info = get_stepper_and_batch(**kwargs)
    if train_stepper_config is None:
        train_stepper_config = CoupledTrainStepperConfig(
            n_coupled_steps=1,
            ocean=ComponentTrainingConfig(loss=StepLossConfig(type="MSE")),
            atmosphere=ComponentTrainingConfig(loss=StepLossConfig(type="MSE")),
        )
    train_stepper = train_stepper_config.get_train_stepper(config, dataset_info)
    return train_stepper, coupled_data, config, dataset_info


def test_coupled_training_with_input_dropout_runs():
    """input_dropout on a coupled component trains without error.

    Each forward step samples its own mask in train mode, so coupled training
    needs no special coordination; the batch must step through successfully.
    """
    train_stepper, coupled_data, _, _ = get_train_stepper_and_batch(
        ocean_in_names=["sst"],
        ocean_out_names=["sst"],
        atmosphere_in_names=["surface_temperature", "ocean_fraction"],
        atmosphere_out_names=["surface_temperature"],
        n_forward_times_ocean=1,
        n_forward_times_atmosphere=2,
        n_samples=2,
        atmosphere_input_dropout=VariableMaskingConfig(default=UniformMaskingConfig(1)),
    )
    output = train_stepper.train_on_batch(
        data=coupled_data.data,
        optimization=NullOptimization(),
    )
    assert "surface_temperature" in output.atmosphere.gen_data


@pytest.mark.parametrize(
    "ocean_fraction_prediction, sea_ice_frac_is_ocean_prog",
    [
        (None, True),
        (None, False),
        (
            CoupledOceanFractionConfig(
                sea_ice_fraction_name="sea_ice_fraction",
                land_fraction_name="land_fraction",
            ),
            True,  # NOTE: required
        ),
        (
            CoupledOceanFractionConfig(
                sea_ice_fraction_name="ocean_sea_ice_fraction",
                land_fraction_name="land_fraction",
                sea_ice_fraction_name_in_atmosphere="sea_ice_fraction",
            ),
            True,  # NOTE: required
        ),
    ],
)
@pytest.mark.parametrize("sea_ice_frac_is_input_to_atmos", [False, True])
def test__get_atmosphere_forcings(
    ocean_fraction_prediction,
    sea_ice_frac_is_input_to_atmos,
    sea_ice_frac_is_ocean_prog,
):
    torch.manual_seed(0)
    ocean_in_names = ["land_fraction", "sst", "a_diag"]
    ocean_out_names = ["sst"]
    sea_ice_frac_name = "sea_ice_frac"
    sea_ice_frac_name_in_atmos = sea_ice_frac_name
    if ocean_fraction_prediction:
        sea_ice_frac_name = ocean_fraction_prediction.sea_ice_fraction_name
        sea_ice_frac_name_in_atmos = (
            ocean_fraction_prediction.sea_ice_fraction_name_in_atmosphere
            or sea_ice_frac_name
        )
    if sea_ice_frac_is_ocean_prog:
        ocean_in_names.append(sea_ice_frac_name)
        ocean_out_names.append(sea_ice_frac_name)
    atmos_in_names = ["land_fraction", "ocean_frac", "sfc_temp"]
    atmos_out_names = ["sfc_temp", "a_diag"]
    if sea_ice_frac_is_input_to_atmos:
        atmos_in_names.append(sea_ice_frac_name)
    config = get_stepper_config(
        ocean_in_names=ocean_in_names,
        ocean_out_names=ocean_out_names,
        atmosphere_in_names=atmos_in_names,
        atmosphere_out_names=atmos_out_names,
        sst_name_in_ocean_data="sst",
        sfc_temp_name_in_atmosphere_data="sfc_temp",
        ocean_fraction_name="ocean_frac",
        ocean_fraction_prediction=ocean_fraction_prediction,
    )
    vertical_coord = Mock(spec=CoupledVerticalCoordinate)
    vertical_coord.atmosphere = NullVerticalCoordinate()
    vertical_coord.ocean = NullVerticalCoordinate()
    sst_mask = torch.ones(N_LAT, N_LON).to(fme.get_device())
    sst_mask[0, 0] = 0
    dataset_info = CoupledDatasetInfoBuilder(
        vcoord=vertical_coord,
        ocean_spatial_mask_provider=SpatialMaskProvider({"mask_2d": sst_mask}),
    ).dataset_info
    coupler = config.get_stepper(dataset_info)
    shape_ocean = (1, 1, N_LAT, N_LON)
    shape_atmos = (1, coupler.n_inner_steps + 1, N_LAT, N_LON)
    forcings_from_ocean = {
        sea_ice_frac_name: torch.rand(*shape_ocean, device=fme.get_device()),
        "sst": torch.rand(*shape_ocean, device=fme.get_device()),
    }
    for tensor in forcings_from_ocean.values():
        # apply mask to ocean data
        tensor[..., 0, 0] = float("nan")
    atmos_forcing_data = {
        "land_fraction": torch.rand(*shape_atmos, device=fme.get_device()),
        "ocean_frac": torch.rand(*shape_atmos, device=fme.get_device()),
    }
    expected_forcings_from_ocean = {
        k: v.clone() for k, v in forcings_from_ocean.items()
    }
    if ocean_fraction_prediction is None:
        expected_forcings_from_ocean["ocean_frac"] = atmos_forcing_data[
            "ocean_frac"
        ].clone()
    elif ocean_fraction_prediction.sea_ice_fraction_name == "sea_ice_fraction":
        expected_forcings_from_ocean["ocean_frac"] = torch.clip(
            1
            - (
                atmos_forcing_data["land_fraction"]
                + forcings_from_ocean[sea_ice_frac_name]
            ),
            min=0.0,
        )
    elif ocean_fraction_prediction.sea_ice_fraction_name == "ocean_sea_ice_fraction":
        # back sea_ice_fraction out of ocean_sea_ice_fraction
        sic = forcings_from_ocean[sea_ice_frac_name] * (
            1 - atmos_forcing_data["land_fraction"]
        )
        expected_forcings_from_ocean[sea_ice_frac_name_in_atmos] = sic
        expected_forcings_from_ocean["ocean_frac"] = torch.clip(
            1 - (atmos_forcing_data["land_fraction"] + sic),
            min=0.0,
        )
    else:
        sea_ice_fraction_name = ocean_fraction_prediction.sea_ice_fraction_name
        raise ValueError(
            "test__get_atmosphere_forcings has CoupledOceanFractionConfig with "
            f"incompatible value {sea_ice_fraction_name=}"
        )

    expected_forcings_from_ocean["ocean_frac"][:, :, 0, 0] = 0.0
    expected_atmos_forcings = {
        "land_fraction": atmos_forcing_data["land_fraction"].clone(),
        "ocean_frac": expected_forcings_from_ocean["ocean_frac"].clone(),
        "sfc_temp": forcings_from_ocean["sst"].clone().expand(*shape_atmos),
    }
    if sea_ice_frac_is_input_to_atmos:
        if ocean_fraction_prediction is None and not sea_ice_frac_is_ocean_prog:
            # sea ice frac comes from atmosphere
            atmos_forcing_data[sea_ice_frac_name_in_atmos] = torch.rand(
                *shape_atmos, device=fme.get_device()
            )
            expected_atmos_forcings[sea_ice_frac_name_in_atmos] = atmos_forcing_data[
                sea_ice_frac_name_in_atmos
            ].clone()
        else:
            # sea ice frac comes from the ocean
            expected_atmos_forcings[sea_ice_frac_name_in_atmos] = (
                expected_forcings_from_ocean[sea_ice_frac_name_in_atmos]
                .clone()
                .expand(*shape_atmos)
            )
    new_atmos_forcings = coupler._get_atmosphere_forcings(
        atmos_forcing_data, forcings_from_ocean
    )
    for name in expected_atmos_forcings:
        torch.testing.assert_close(
            new_atmos_forcings[name], torch.nan_to_num(expected_atmos_forcings[name])
        )


def test__get_ocean_forcings():
    torch.manual_seed(0)
    ocean_in_names = ["o_exog", "exog", "sst", "a_diag"]
    ocean_out_names = ["sst"]
    atmos_in_names = ["exog", "ocean_frac", "sfc_temp"]
    atmos_out_names = ["a_diag", "sfc_temp"]
    config = get_stepper_config(
        ocean_in_names=ocean_in_names,
        ocean_out_names=ocean_out_names,
        atmosphere_in_names=atmos_in_names,
        atmosphere_out_names=atmos_out_names,
        sst_name_in_ocean_data="sst",
        sfc_temp_name_in_atmosphere_data="sfc_temp",
        ocean_fraction_name="ocean_frac",
    )
    vertical_coord = Mock(spec=CoupledVerticalCoordinate)
    vertical_coord.atmosphere = NullVerticalCoordinate()
    vertical_coord.ocean = NullVerticalCoordinate()
    dataset_info = CoupledDatasetInfoBuilder(vcoord=vertical_coord).dataset_info
    coupler = config.get_stepper(dataset_info)
    ocean_shape = (1, 2, N_LAT, N_LON)
    atmos_shape = (1, 2, N_LAT, N_LON)
    ocean_data = {
        "o_exog": torch.rand(*ocean_shape, device=fme.get_device()),
        "sst": torch.rand(*ocean_shape, device=fme.get_device()),
    }
    atmos_gen = {"a_diag": torch.rand(*atmos_shape, device=fme.get_device())}
    atmos_forcings = {"exog": torch.rand(*atmos_shape, device=fme.get_device())}
    expected_ocean_forcings = {
        "o_exog": ocean_data["o_exog"].clone(),
        "exog": atmos_forcings["exog"].mean(dim=1),
        "a_diag": atmos_gen["a_diag"].mean(dim=1),
    }
    new_ocean_forcings = coupler._get_ocean_forcings(
        ocean_data, atmos_gen, atmos_forcings
    )
    assert new_ocean_forcings.keys() == expected_ocean_forcings.keys()
    # next step forcing
    torch.testing.assert_close(
        new_ocean_forcings["a_diag"][:, 1], expected_ocean_forcings["a_diag"]
    )
    assert torch.all(new_ocean_forcings["a_diag"][:, 0].isnan())
    # shared exogenous forcing
    torch.testing.assert_close(
        new_ocean_forcings["exog"][:, 0], expected_ocean_forcings["exog"]
    )
    assert torch.all(new_ocean_forcings["exog"][:, 1].isnan())
    # ocean-specific exogenous forcing
    torch.testing.assert_close(
        new_ocean_forcings["o_exog"], expected_ocean_forcings["o_exog"]
    )


def test_ocean_forcing_window_names_include_prescribed_prognostics():
    "Prescribed ocean prognostics (e.g. SST, layer T) must appear in forcing window."
    ocean_in_names = ["o_exog", "exog", "sst", "a_diag", "sfc_temp", "thetao_18"]
    ocean_out_names = ["sst", "thetao_18"]
    atmos_in_names = ["exog", "ocean_frac", "sfc_temp"]
    atmos_out_names = ["a_diag", "sfc_temp"]
    config = get_stepper_config(
        ocean_in_names=ocean_in_names,
        ocean_out_names=ocean_out_names,
        atmosphere_in_names=atmos_in_names,
        atmosphere_out_names=atmos_out_names,
        sst_name_in_ocean_data="sst",
        sfc_temp_name_in_atmosphere_data="sfc_temp",
        ocean_fraction_name="ocean_frac",
        ocean_prescribed_prognostic_names=["sst", "thetao_18"],
    )
    assert set(config.ocean_forcing_window_names) == (
        set(config.ocean_forcing_exogenous_names)
        - set(config.shared_forcing_exogenous_names)
        | {"sst", "thetao_18"}
    )
    reqs = config.get_forcing_window_data_requirements(1)
    assert "thetao_18" in reqs.ocean_requirements.names
    assert "sst" in reqs.ocean_requirements.names


def test_atmosphere_forcing_window_names_include_prescribed_prognostics():
    "Prescribed atmosphere prognostics must appear in the atmosphere forcing window."
    ocean_in_names = ["o_exog", "exog", "sst", "a_diag", "sfc_temp"]
    ocean_out_names = ["sst"]
    atmos_in_names = ["exog", "ocean_frac", "sfc_temp", "a_prog"]
    atmos_out_names = ["a_diag", "sfc_temp", "a_prog"]
    config = get_stepper_config(
        ocean_in_names=ocean_in_names,
        ocean_out_names=ocean_out_names,
        atmosphere_in_names=atmos_in_names,
        atmosphere_out_names=atmos_out_names,
        sst_name_in_ocean_data="sst",
        sfc_temp_name_in_atmosphere_data="sfc_temp",
        ocean_fraction_name="ocean_frac",
        atmosphere_prescribed_prognostic_names=["a_prog"],
    )
    assert set(config.atmosphere_forcing_window_names) == (
        set(config.atmosphere_forcing_exogenous_names) | {"a_prog"}
    )
    reqs = config.get_forcing_window_data_requirements(1)
    assert "a_prog" in reqs.atmosphere_requirements.names


def test__get_atmosphere_forcings_includes_prescribed_prognostic_tensors():
    torch.manual_seed(1)
    ocean_in_names = ["o_exog", "exog", "sst", "a_diag", "sfc_temp"]
    ocean_out_names = ["sst"]
    atmos_in_names = ["exog", "ocean_frac", "sfc_temp", "a_prog"]
    atmos_out_names = ["a_diag", "sfc_temp", "a_prog"]
    config = get_stepper_config(
        ocean_in_names=ocean_in_names,
        ocean_out_names=ocean_out_names,
        atmosphere_in_names=atmos_in_names,
        atmosphere_out_names=atmos_out_names,
        sst_name_in_ocean_data="sst",
        sfc_temp_name_in_atmosphere_data="sfc_temp",
        ocean_fraction_name="ocean_frac",
        atmosphere_prescribed_prognostic_names=["a_prog"],
    )
    vertical_coord = Mock(spec=CoupledVerticalCoordinate)
    vertical_coord.atmosphere = NullVerticalCoordinate()
    vertical_coord.ocean = NullVerticalCoordinate()
    dataset_info = CoupledDatasetInfoBuilder(vcoord=vertical_coord).dataset_info
    coupler = config.get_stepper(dataset_info)
    n_atmos = coupler.n_inner_steps + 1
    atmos_shape = (1, n_atmos, N_LAT, N_LON)
    ocean_shape = (1, 1, N_LAT, N_LON)
    atmos_data = {
        "exog": torch.rand(*atmos_shape, device=fme.get_device()),
        "ocean_frac": torch.rand(*atmos_shape, device=fme.get_device()),
        "a_prog": torch.rand(*atmos_shape, device=fme.get_device()),
    }
    ocean_ic = {"sst": torch.rand(*ocean_shape, device=fme.get_device())}
    new_atmos_forcings = coupler._get_atmosphere_forcings(atmos_data, ocean_ic)
    torch.testing.assert_close(new_atmos_forcings["a_prog"], atmos_data["a_prog"])


def test_config_raises_on_ocean_supplied_prescribed_collision():
    "Prescribing an atmosphere name the ocean also supplies must fail at config build."
    ocean_in_names = ["o_exog", "exog", "sst", "a_diag", "sfc_temp"]
    ocean_out_names = ["sst"]
    atmos_in_names = ["exog", "ocean_frac", "sfc_temp"]
    atmos_out_names = ["a_diag", "sfc_temp"]
    with pytest.raises(ValueError, match="overlap ocean-supplied"):
        get_stepper_config(
            ocean_in_names=ocean_in_names,
            ocean_out_names=ocean_out_names,
            atmosphere_in_names=atmos_in_names,
            atmosphere_out_names=atmos_out_names,
            sst_name_in_ocean_data="sst",
            sfc_temp_name_in_atmosphere_data="sfc_temp",
            ocean_fraction_name="ocean_frac",
            # sfc_temp is supplied to the atmosphere from the ocean SST;
            # prescribing it would be silently overwritten.
            atmosphere_prescribed_prognostic_names=["sfc_temp"],
        )


def test__get_ocean_forcings_includes_prescribed_prognostic_tensors():
    torch.manual_seed(1)
    ocean_in_names = ["o_exog", "exog", "sst", "a_diag", "sfc_temp", "thetao_18"]
    ocean_out_names = ["sst", "thetao_18"]
    atmos_in_names = ["exog", "ocean_frac", "sfc_temp"]
    atmos_out_names = ["a_diag", "sfc_temp"]
    config = get_stepper_config(
        ocean_in_names=ocean_in_names,
        ocean_out_names=ocean_out_names,
        atmosphere_in_names=atmos_in_names,
        atmosphere_out_names=atmos_out_names,
        sst_name_in_ocean_data="sst",
        sfc_temp_name_in_atmosphere_data="sfc_temp",
        ocean_fraction_name="ocean_frac",
        ocean_prescribed_prognostic_names=["thetao_18"],
    )
    vertical_coord = Mock(spec=CoupledVerticalCoordinate)
    vertical_coord.atmosphere = NullVerticalCoordinate()
    vertical_coord.ocean = NullVerticalCoordinate()
    dataset_info = CoupledDatasetInfoBuilder(vcoord=vertical_coord).dataset_info
    coupler = config.get_stepper(dataset_info)
    ocean_shape = (1, 2, N_LAT, N_LON)
    atmos_shape = (1, 2, N_LAT, N_LON)
    ocean_data = {
        "o_exog": torch.rand(*ocean_shape, device=fme.get_device()),
        "sst": torch.rand(*ocean_shape, device=fme.get_device()),
        "thetao_18": torch.rand(*ocean_shape, device=fme.get_device()),
    }
    atmos_gen = {
        "a_diag": torch.rand(*atmos_shape, device=fme.get_device()),
        "sfc_temp": torch.rand(*atmos_shape, device=fme.get_device()),
    }
    atmos_forcings = {"exog": torch.rand(*atmos_shape, device=fme.get_device())}
    new_ocean_forcings = coupler._get_ocean_forcings(
        ocean_data, atmos_gen, atmos_forcings
    )
    torch.testing.assert_close(new_ocean_forcings["thetao_18"], ocean_data["thetao_18"])


def test_predict_paired():
    ocean_in_names = ["o_prog", "o_sfc_temp", "o_mask", "a_diag"]
    ocean_out_names = ["o_prog", "o_sfc_temp", "o_diag"]
    atmos_in_names = ["a_prog", "a_sfc_temp", "ocean_frac", "o_prog"]
    atmos_out_names = ["a_prog", "a_sfc_temp", "a_diag"]

    class Ocean(torch.nn.Module):
        def forward(self, x):
            # in: [o_prog, o_sfc_temp, a_diag_avg]
            # out: [o_prog + 1, o_sfc_temp + 1, o_diag = o_prog + a_diag_avg + 1]
            o_prog = x[:, :1]
            o_sfc_temp = x[:, :1]
            o_diag = o_prog + x[:, -1:]
            return torch.concat([o_prog, o_sfc_temp, o_diag], dim=1) + 1

    class Atmos(torch.nn.Module):
        # in: [a_prog, a_sfc_temp, ocean_fraction, o_prog]
        # out: [a_prog + 2, a_sfc_temp + 2, a_diag = a_prog + o_prog + 2]
        def forward(self, x):
            a_prog = x[:, :1]
            a_sfc_temp = x[:, 1:2]
            a_diag = a_prog + x[:, -1:]
            return torch.concat([a_prog, a_sfc_temp, a_diag], dim=1) + 2

    coupler, coupled_data, _, _ = get_stepper_and_batch(
        ocean_in_names=ocean_in_names,
        ocean_out_names=ocean_out_names,
        atmosphere_in_names=atmos_in_names,
        atmosphere_out_names=atmos_out_names,
        n_forward_times_ocean=2,
        n_forward_times_atmosphere=4,
        n_samples=3,
        sst_name_in_ocean_data="o_sfc_temp",
        sfc_temp_name_in_atmosphere_data="a_sfc_temp",
        ocean_fraction_name="ocean_frac",
        ocean_builder=ModuleSelector(type="prebuilt", config={"module": Ocean()}),
        atmosphere_builder=ModuleSelector(type="prebuilt", config={"module": Atmos()}),
    )
    data = coupled_data.data

    atmos_prognostic_names = coupler.atmosphere.prognostic_names
    ocean_prognostic_names = coupler.ocean.prognostic_names
    atmos_prognostic = data.atmosphere_data.get_start(
        atmos_prognostic_names, n_ic_timesteps=1
    )
    ocean_prognostic = data.ocean_data.get_start(
        ocean_prognostic_names, n_ic_timesteps=1
    )
    ic = CoupledPrognosticState(
        atmosphere_data=atmos_prognostic, ocean_data=ocean_prognostic
    )

    paired_data, prognostic_state = coupler.predict_paired(
        initial_condition=ic,
        forcing=data,
    )
    assert isinstance(paired_data, CoupledPairedData)
    assert isinstance(prognostic_state, CoupledPrognosticState)

    # first two predicted atmos surface_temperature replaced by the ocean
    # initial condition sea surface temperature
    for i in range(2):
        mask = torch.round(
            torch.minimum(
                data.atmosphere_data.data["ocean_frac"][:, i + 1],
                data.ocean_data.data["o_mask"][:, 0],
            )
        )
        atmos_sst = paired_data.atmosphere_data.prediction["a_sfc_temp"][:, i] * mask
        ocean_sst = data.ocean_data.data["o_sfc_temp"][:, 0] * mask
        torch.testing.assert_close(atmos_sst, ocean_sst)

    # next two predicted atmos surface_temperature replaced by the ocean
    # predicted sea surface temperature
    for i in range(2, 4):
        mask = torch.round(
            torch.minimum(
                data.atmosphere_data.data["ocean_frac"][:, i + 1],
                data.ocean_data.data["o_mask"][:, 1],
            )
        )
        atmos_sst = paired_data.atmosphere_data.prediction["a_sfc_temp"][:, i] * mask
        ocean_sst = paired_data.ocean_data.prediction["o_sfc_temp"][:, 0] * mask
        torch.testing.assert_close(atmos_sst, ocean_sst)

    a_prog_ic = data.atmosphere_data.data["a_prog"].select(dim=1, index=0)
    o_prog_ic = data.ocean_data.data["o_prog"].select(dim=1, index=0)

    # check o_prog computations
    for i in range(2):
        o_prog_pred = o_prog_ic + (i + 1)
        torch.testing.assert_close(
            paired_data.ocean_data.prediction["o_prog"].select(dim=1, index=i),
            o_prog_pred,
        )

    # check a_prog computations
    for i in range(4):
        a_prog_pred = a_prog_ic + (i + 1) * 2
        torch.testing.assert_close(
            paired_data.atmosphere_data.prediction["a_prog"].select(dim=1, index=i),
            a_prog_pred,
        )

    # check first two a_diag computations
    a_diag0 = a_prog_ic + o_prog_ic + 2
    a_diag1 = (a_prog_ic + 2) + o_prog_ic + 2
    torch.testing.assert_close(
        paired_data.atmosphere_data.prediction["a_diag"].select(dim=1, index=0),
        a_diag0,
    )
    torch.testing.assert_close(
        paired_data.atmosphere_data.prediction["a_diag"].select(dim=1, index=1),
        a_diag1,
    )

    # check first o_diag computation
    o_diag0 = (a_diag0 + a_diag1) / 2 + o_prog_ic + 1
    torch.testing.assert_close(
        paired_data.ocean_data.prediction["o_diag"].select(dim=1, index=0),
        o_diag0,
    )

    # check next two a_diag computations
    a_diag2 = (a_prog_ic + 2 + 2) + (o_prog_ic + 1) + 2
    a_diag3 = (a_prog_ic + 2 + 2 + 2) + (o_prog_ic + 1) + 2
    torch.testing.assert_close(
        paired_data.atmosphere_data.prediction["a_diag"].select(dim=1, index=2),
        a_diag2,
    )
    torch.testing.assert_close(
        paired_data.atmosphere_data.prediction["a_diag"].select(dim=1, index=3),
        a_diag3,
    )

    # check second o_diag computation
    o_diag1 = (a_diag2 + a_diag3) / 2 + (o_prog_ic + 1) + 1
    torch.testing.assert_close(
        paired_data.ocean_data.prediction["o_diag"].select(dim=1, index=1),
        o_diag1,
    )


def test_predict_paired_threads_stepper_state():
    """Stepper state attached to the initial condition must survive the coupled
    rollout into the final prognostic state, so restarts can carry it.

    Each component's state has to pass through the SST prescription and the
    per-coupled-step initial-condition rebuild, so a two-coupled-step rollout
    exercises every hand-off point.
    """
    ocean_in_names = ["o_prog", "o_sfc_temp", "o_mask", "a_diag"]
    ocean_out_names = ["o_prog", "o_sfc_temp", "o_diag"]
    atmos_in_names = ["a_prog", "a_sfc_temp", "ocean_frac", "o_prog"]
    atmos_out_names = ["a_prog", "a_sfc_temp", "a_diag"]

    class Ocean(torch.nn.Module):
        def forward(self, x):
            return torch.concat([x[:, :1], x[:, :1], x[:, :1]], dim=1)

    class Atmos(torch.nn.Module):
        def forward(self, x):
            return torch.concat([x[:, :1], x[:, 1:2], x[:, :1]], dim=1)

    coupler, coupled_data, _, _ = get_stepper_and_batch(
        ocean_in_names=ocean_in_names,
        ocean_out_names=ocean_out_names,
        atmosphere_in_names=atmos_in_names,
        atmosphere_out_names=atmos_out_names,
        n_forward_times_ocean=2,
        n_forward_times_atmosphere=4,
        n_samples=3,
        sst_name_in_ocean_data="o_sfc_temp",
        sfc_temp_name_in_atmosphere_data="a_sfc_temp",
        ocean_fraction_name="ocean_frac",
        ocean_builder=ModuleSelector(type="prebuilt", config={"module": Ocean()}),
        atmosphere_builder=ModuleSelector(type="prebuilt", config={"module": Atmos()}),
    )
    data = coupled_data.data

    atmos_prognostic = data.atmosphere_data.get_start(
        coupler.atmosphere.prognostic_names, n_ic_timesteps=1
    ).with_random_state(RandomState.from_seed(0))
    ocean_prognostic = data.ocean_data.get_start(
        coupler.ocean.prognostic_names, n_ic_timesteps=1
    ).with_random_state(RandomState.from_seed(1))
    ic = CoupledPrognosticState(
        atmosphere_data=atmos_prognostic, ocean_data=ocean_prognostic
    )

    _, prognostic_state = coupler.predict_paired(
        initial_condition=ic,
        forcing=data,
    )

    atmos_state = prognostic_state.atmosphere_data.as_batch_data().stepper_state
    ocean_state = prognostic_state.ocean_data.as_batch_data().stepper_state
    assert atmos_state is not None
    assert atmos_state.random_state is not None
    assert ocean_state is not None
    assert ocean_state.random_state is not None
    # the deterministic test modules never draw from the generators, so the
    # states must be exactly the seeded initial states, not reseeded ones
    torch.testing.assert_close(
        atmos_state.random_state.generator.get_state(),
        RandomState.from_seed(0).generator.get_state(),
    )
    torch.testing.assert_close(
        ocean_state.random_state.generator.get_state(),
        RandomState.from_seed(1).generator.get_state(),
    )


def test_predict_paired_with_derived_variables():
    ocean_in_names = (
        [f"thetao_{i}" for i in range(NZ - 1)]
        + ["sst"]
        + [f"mask_{i}" for i in range(NZ - 1)]
    )
    ocean_out_names = ocean_in_names
    atmos_prog_names = [f"specific_total_water_{i}" for i in range(NZ - 1)] + [
        "PRESsfc",
        "surface_temperature",
    ]
    atmos_out_names = atmos_prog_names + ["LHFLX"]

    coupler, coupled_data, _, _ = get_stepper_and_batch(
        ocean_in_names=ocean_in_names,
        ocean_out_names=ocean_out_names,
        atmosphere_in_names=atmos_prog_names + ["ocean_fraction"],
        atmosphere_out_names=atmos_out_names,
        n_forward_times_ocean=1,
        n_forward_times_atmosphere=2,
        n_samples=3,
    )
    data = coupled_data.data

    atmos_prognostic_names = coupler.atmosphere.prognostic_names
    ocean_prognostic_names = coupler.ocean.prognostic_names
    atmos_prognostic = data.atmosphere_data.get_start(
        atmos_prognostic_names, n_ic_timesteps=1
    )
    ocean_prognostic = data.ocean_data.get_start(
        ocean_prognostic_names, n_ic_timesteps=1
    )
    ic = CoupledPrognosticState(
        atmosphere_data=atmos_prognostic, ocean_data=ocean_prognostic
    )

    paired_data, _ = coupler.predict_paired(
        initial_condition=ic,
        forcing=data,
        compute_derived_variables=True,
    )
    expected_atmos_derived = ["surface_pressure_due_to_dry_air", "total_water_path"]
    for name in expected_atmos_derived:
        assert name in paired_data.atmosphere_data.prediction


def test_train_on_batch_with_derived_variables():
    ocean_in_names = (
        [f"thetao_{i}" for i in range(NZ - 1)]
        + ["sst"]
        + [f"mask_{i}" for i in range(NZ - 1)]
    )
    ocean_out_names = ocean_in_names
    atmos_prog_names = [f"specific_total_water_{i}" for i in range(NZ - 1)] + [
        "PRESsfc",
        "surface_temperature",
    ]
    atmos_out_names = atmos_prog_names + ["LHFLX"]
    train_stepper, coupled_data, _, _ = get_train_stepper_and_batch(
        ocean_in_names=ocean_in_names,
        ocean_out_names=ocean_out_names,
        atmosphere_in_names=atmos_prog_names + ["ocean_fraction"],
        atmosphere_out_names=atmos_out_names,
        n_forward_times_ocean=1,
        n_forward_times_atmosphere=2,
        n_samples=3,
    )
    output = train_stepper.train_on_batch(
        data=coupled_data.data,
        optimization=NullOptimization(),
        compute_derived_variables=True,
    )
    expected_atmos_derived = ["surface_pressure_due_to_dry_air", "total_water_path"]
    for name in expected_atmos_derived:
        assert name in output.atmosphere.gen_data


def test_reloaded_stepper_gives_same_prediction():
    torch.manual_seed(0)
    config = CoupledStepperConfig(
        atmosphere=ComponentConfig(
            timedelta="1D",
            stepper=StepperConfig(
                step=StepSelector(
                    type="single_module",
                    config=dataclasses.asdict(
                        SingleModuleStepConfig(
                            builder=ModuleSelector(
                                type="SphericalFourierNeuralOperatorNet",
                                config={"scale_factor": 1},
                            ),
                            in_names=["a", "a_sfc", "constant_mask"],
                            out_names=["a", "a_sfc"],
                            normalization=trivial_network_and_loss_normalization(
                                ["a", "a_sfc", "constant_mask"]
                            ),
                            ocean=OceanConfig(
                                surface_temperature_name="a_sfc",
                                ocean_fraction_name="constant_mask",
                            ),
                        ),
                    ),
                ),
            ),
        ),
        ocean=ComponentConfig(
            timedelta="2D",
            stepper=StepperConfig(
                step=StepSelector(
                    type="single_module",
                    config=dataclasses.asdict(
                        SingleModuleStepConfig(
                            builder=ModuleSelector(
                                type="SphericalFourierNeuralOperatorNet",
                                config={"scale_factor": 1},
                            ),
                            in_names=["o", "o_sfc", "o_mask"],
                            out_names=["o", "o_sfc"],
                            normalization=trivial_network_and_loss_normalization(
                                ["o", "o_sfc", "o_mask"]
                            ),
                            corrector=CorrectorSelector("ocean_corrector", {}),
                        ),
                    ),
                ),
            ),
        ),
        sst_name="o_sfc",
    )
    vertical_coord = Mock(spec=CoupledVerticalCoordinate)
    vertical_coord.atmosphere = NullVerticalCoordinate()
    vertical_coord.ocean = NullVerticalCoordinate()
    dataset_info = CoupledDatasetInfoBuilder(vcoord=vertical_coord).dataset_info
    stepper = config.get_stepper(dataset_info)
    new_stepper = CoupledStepper.from_state(stepper.get_state())
    data = get_coupled_data(
        ["o", "o_sfc", "o_mask"],
        ["a", "a_sfc", "constant_mask"],
        n_forward_times_ocean=2,
        n_forward_times_atmosphere=4,
        n_samples=1,
    )
    train_stepper_config = CoupledTrainStepperConfig(
        n_coupled_steps=2,
        ocean=ComponentTrainingConfig(loss=StepLossConfig(type="MSE")),
        atmosphere=ComponentTrainingConfig(loss=StepLossConfig(type="MSE")),
    )
    first_result = CoupledTrainStepper(
        stepper=stepper, config=train_stepper_config
    ).train_on_batch(
        data=data.data,
        optimization=NullOptimization(),
    )
    second_result = CoupledTrainStepper(
        stepper=new_stepper, config=train_stepper_config
    ).train_on_batch(
        data=data.data,
        optimization=NullOptimization(),
    )
    torch.testing.assert_close(
        first_result.total_metrics["loss"], second_result.total_metrics["loss"]
    )
    for metric in ["loss/ocean", "loss/ocean_step_0", "loss/ocean_step_1"]:
        torch.testing.assert_close(
            first_result.ocean.metrics[metric], second_result.ocean.metrics[metric]
        )
    for name in ["o", "o_sfc"]:
        torch.testing.assert_close(
            first_result.ocean.gen_data[name], second_result.ocean.gen_data[name]
        )
        torch.testing.assert_close(
            first_result.ocean.target_data[name],
            second_result.ocean.target_data[name],
        )
    for metric in [
        "loss/atmosphere",
        "loss/atmosphere_step_0",
        "loss/atmosphere_step_1",
        "loss/atmosphere_step_2",
        "loss/atmosphere_step_3",
    ]:
        torch.testing.assert_close(
            first_result.atmosphere.metrics[metric],
            second_result.atmosphere.metrics[metric],
        )
    for name in ["a", "a_sfc"]:
        torch.testing.assert_close(
            first_result.atmosphere.gen_data[name],
            second_result.atmosphere.gen_data[name],
        )
        torch.testing.assert_close(
            first_result.atmosphere.target_data[name],
            second_result.atmosphere.target_data[name],
        )


def test_set_train_eval():
    stepper, _, _, _ = get_stepper_and_batch(
        ["sst", "mask_0"],
        ["sst"],
        ["surface_temperature", "ocean_fraction"],
        ["surface_temperature"],
        1,
        1,
        1,
    )
    for module in stepper.modules:
        assert module.training
    stepper.set_eval()
    for module in stepper.modules:
        assert not module.training
    stepper.set_train()
    for module in stepper.modules:
        assert module.training


@pytest.mark.parametrize("optimize_last_step_only", [True, False])
def test_train_on_batch_optimize_last_step_only(optimize_last_step_only: bool):
    torch.manual_seed(0)
    n_forward_times_ocean = 2
    n_forward_times_atmosphere = 4

    train_stepper_config = CoupledTrainStepperConfig(
        n_coupled_steps=2,
        ocean=ComponentTrainingConfig(
            loss=StepLossConfig(type="MSE"),
            optimize_last_step_only=optimize_last_step_only,
        ),
        atmosphere=ComponentTrainingConfig(
            loss=StepLossConfig(type="MSE"),
            optimize_last_step_only=optimize_last_step_only,
        ),
    )
    train_stepper, coupled_data, _, _ = get_train_stepper_and_batch(
        train_stepper_config=train_stepper_config,
        ocean_in_names=["sst", "mask_0"],
        ocean_out_names=["sst"],
        atmosphere_in_names=["surface_temperature", "ocean_fraction"],
        atmosphere_out_names=["surface_temperature"],
        n_forward_times_ocean=n_forward_times_ocean,
        n_forward_times_atmosphere=n_forward_times_atmosphere,
        n_samples=3,
    )
    optimization = Mock(wraps=NullOptimization())
    train_stepper.train_on_batch(
        data=coupled_data.data,
        optimization=optimization,
    )
    n_total_atmos = n_forward_times_atmosphere
    n_total_ocean = n_forward_times_ocean
    if optimize_last_step_only:
        # only the last atmosphere step and last ocean step are optimized
        assert len(optimization.accumulate_loss.call_args_list) == 2
    else:
        # all atmosphere and ocean steps are optimized
        expected_calls = n_total_atmos + n_total_ocean
        assert len(optimization.accumulate_loss.call_args_list) == expected_calls


@pytest.mark.parametrize("optimize_last_step_only", [True, False])
def test_train_on_batch_optimize_last_step_only_with_n_steps(
    optimize_last_step_only: bool,
):
    torch.manual_seed(0)
    n_forward_times_ocean = 2
    n_forward_times_atmosphere = 4
    atmos_n_steps = 3
    ocean_n_steps = 1

    train_stepper_config = CoupledTrainStepperConfig(
        n_coupled_steps=2,
        ocean=ComponentTrainingConfig(
            loss=StepLossConfig(type="MSE"),
            n_steps=ocean_n_steps,
            optimize_last_step_only=optimize_last_step_only,
        ),
        atmosphere=ComponentTrainingConfig(
            loss=StepLossConfig(type="MSE"),
            n_steps=atmos_n_steps,
            optimize_last_step_only=optimize_last_step_only,
        ),
    )
    train_stepper, coupled_data, _, _ = get_train_stepper_and_batch(
        train_stepper_config=train_stepper_config,
        ocean_in_names=["sst", "mask_0"],
        ocean_out_names=["sst"],
        atmosphere_in_names=["surface_temperature", "ocean_fraction"],
        atmosphere_out_names=["surface_temperature"],
        n_forward_times_ocean=n_forward_times_ocean,
        n_forward_times_atmosphere=n_forward_times_atmosphere,
        n_samples=3,
    )
    optimization = Mock(wraps=NullOptimization())
    train_stepper.train_on_batch(
        data=coupled_data.data,
        optimization=optimization,
    )
    if optimize_last_step_only:
        # atmos: only step min(3,4)-1=2 is optimized
        # ocean: only step min(1,2)-1=0 is optimized
        assert len(optimization.accumulate_loss.call_args_list) == 2
    else:
        # atmos: steps 0,1,2 are optimized (n_steps=3)
        # ocean: step 0 is optimized (n_steps=1)
        expected_calls = atmos_n_steps + ocean_n_steps
        assert len(optimization.accumulate_loss.call_args_list) == expected_calls


def test_train_on_batch_stochastic_n_steps():
    from fme.ace.stepper.time_length_probabilities import (
        TimeLengthProbabilities,
        TimeLengthProbability,
    )

    torch.manual_seed(0)
    n_forward_times_ocean = 2
    n_forward_times_atmosphere = 4

    # Deterministic sampler: atmosphere always samples n_steps=2,
    # ocean always samples n_steps=1.
    atmos_sampler = TimeLengthProbabilities(
        outcomes=[TimeLengthProbability(steps=2, probability=1.0)]
    )
    ocean_sampler = TimeLengthProbabilities(
        outcomes=[TimeLengthProbability(steps=1, probability=1.0)]
    )
    train_stepper_config = CoupledTrainStepperConfig(
        n_coupled_steps=1,
        ocean=ComponentTrainingConfig(
            loss=StepLossConfig(type="MSE"),
            n_steps=ocean_sampler,
        ),
        atmosphere=ComponentTrainingConfig(
            loss=StepLossConfig(type="MSE"),
            n_steps=atmos_sampler,
        ),
    )
    train_stepper, coupled_data, _, _ = get_train_stepper_and_batch(
        train_stepper_config=train_stepper_config,
        ocean_in_names=["sst", "mask_0"],
        ocean_out_names=["sst"],
        atmosphere_in_names=["surface_temperature", "ocean_fraction"],
        atmosphere_out_names=["surface_temperature"],
        n_forward_times_ocean=n_forward_times_ocean,
        n_forward_times_atmosphere=n_forward_times_atmosphere,
        n_samples=3,
    )
    optimization = Mock(wraps=NullOptimization())
    train_stepper.train_on_batch(
        data=coupled_data.data,
        optimization=optimization,
    )
    # atmos: n_steps=2, so steps 0 and 1 are optimized (out of 4 total)
    # ocean: n_steps=1, so step 0 is optimized (out of 2 total)
    expected_calls = 2 + 1
    assert len(optimization.accumulate_loss.call_args_list) == expected_calls


# ---------------------------------------------------------------------------
# Per-batch objective draw (objective_per_batch)
# ---------------------------------------------------------------------------

_BOTH_REALMS = ObjectivePerBatchConfig(atmosphere=1.0, ocean=1.0)


def _mse_component(**kwargs) -> ComponentTrainingConfig:
    return ComponentTrainingConfig(loss=StepLossConfig(type="MSE"), **kwargs)


@pytest.mark.parametrize(
    "kwargs, match",
    [
        pytest.param(
            {
                "objective_per_batch": _BOTH_REALMS,
                "optimize_single_component_per_batch": True,
            },
            "not both",
            id="flag_and_mapping",
        ),
        pytest.param(
            {"objective_per_batch": {}},
            "at least one weight",
            id="all_weights_zero",
        ),
        pytest.param(
            {"objective_per_batch": {"atmosphere": 1.0, "ocean": -1.0}},
            "must be >= 0",
            id="negative_weight",
        ),
        pytest.param(
            {
                "ocean": {"loss_weight": 0.0},
                "objective_per_batch": {"atmosphere": 1.0, "ocean": 1.0},
            },
            "statically null",
            id="null_realm_zero_loss_weight",
        ),
        pytest.param(
            {
                "ocean": {"n_steps": 0},
                "objective_per_batch": {"atmosphere": 1.0, "ocean": 1.0},
            },
            "statically null",
            id="null_realm_zero_n_steps",
        ),
        pytest.param(
            {"ocean": {"n_steps": 0}, "optimize_single_component_per_batch": True},
            "statically null",
            id="deprecated_flag_null_realm",
        ),
        pytest.param(
            {"objective_per_batch": {"atmosphere": 1.0, "joint": 1.0}},
            "requires joint_pairs",
            id="joint_without_pairs",
        ),
        pytest.param({"joint_pairs": []}, "non-empty", id="empty_pairs"),
        pytest.param({"joint_pairs": [[1]]}, "non-empty", id="short_pair"),
        pytest.param({"joint_pairs": [[0, 1]]}, "non-empty", id="zero_index"),
    ],
)
def test_objective_per_batch_config_validation(kwargs, match):
    kwargs = dict(kwargs)
    ocean_kwargs = kwargs.pop("ocean", {})
    objective = kwargs.pop("objective_per_batch", None)
    with pytest.raises(ValueError, match=match):
        CoupledTrainStepperConfig(
            n_coupled_steps=1,
            ocean=_mse_component(**ocean_kwargs),
            atmosphere=_mse_component(),
            objective_per_batch=(
                ObjectivePerBatchConfig(**objective)
                if isinstance(objective, dict)
                else objective
            ),
            **kwargs,
        )


def test_objective_per_batch_weight_zero_on_null_realm_accepted():
    config = CoupledTrainStepperConfig(
        n_coupled_steps=1,
        ocean=_mse_component(n_steps=0),
        atmosphere=_mse_component(),
        objective_per_batch=ObjectivePerBatchConfig(atmosphere=1.0),
    )
    assert config.objective_per_batch == ObjectivePerBatchConfig(atmosphere=1.0)


def test_deprecated_single_component_flag():
    with pytest.warns(DeprecationWarning, match="objective_per_batch"):
        config = CoupledTrainStepperConfig(
            n_coupled_steps=1,
            ocean=_mse_component(),
            atmosphere=_mse_component(),
            optimize_single_component_per_batch=True,
        )
    assert config.objective_per_batch == _BOTH_REALMS
    assert not config.optimize_single_component_per_batch
    replaced = dataclasses.replace(config, n_coupled_steps=2)
    assert replaced.objective_per_batch == _BOTH_REALMS


def _objective_stepper_and_batch(ocean_n_steps=None, atmos_n_steps=None):
    """Build a CoupledTrainStepper + batch with both realms non-null and
    objective_per_batch {atmosphere: 1, ocean: 1}."""
    train_stepper_config = CoupledTrainStepperConfig(
        n_coupled_steps=1,
        ocean=_mse_component(n_steps=ocean_n_steps),
        atmosphere=_mse_component(n_steps=atmos_n_steps),
        objective_per_batch=_BOTH_REALMS,
    )
    train_stepper, coupled_data, _, _ = get_train_stepper_and_batch(
        train_stepper_config=train_stepper_config,
        ocean_in_names=["sst", "mask_0"],
        ocean_out_names=["sst"],
        atmosphere_in_names=["surface_temperature", "ocean_fraction"],
        atmosphere_out_names=["surface_temperature"],
        n_forward_times_ocean=2,
        n_forward_times_atmosphere=4,
        n_samples=3,
    )
    return train_stepper, coupled_data


def _batch_objective(train_stepper) -> str:
    """The one realm whose first step is optimized in the current batch."""
    (realm,) = [
        realm
        for realm in ("ocean", "atmosphere")
        if train_stepper._loss.step_is_optimized(realm, 0)
    ]
    return realm


def test_objective_redrawn_per_train_on_batch():
    torch.manual_seed(0)
    train_stepper, coupled_data = _objective_stepper_and_batch()
    selected = []
    for _ in range(20):  # fixed seed; both realms appear under equal weights
        stepped = train_stepper.train_on_batch(
            data=coupled_data.data, optimization=NullOptimization()
        )
        sel = _batch_objective(train_stepper)
        selected.append(sel)
        # within a batch only the drawn realm carries per-step loss metrics
        # (training path), so the other realm contributes zero loss.
        ocean_step_keys = [k for k in stepped.ocean.metrics if "_step_" in k]
        atmos_step_keys = [k for k in stepped.atmosphere.metrics if "_step_" in k]
        if sel == "ocean":
            assert ocean_step_keys and not atmos_step_keys
        else:
            assert atmos_step_keys and not ocean_step_keys
    assert set(selected) == {"ocean", "atmosphere"}


def test_objective_validation_loss_follows_draw_and_reproducible():
    torch.manual_seed(0)
    # One optimized step per realm so the accumulate_loss count maps cleanly to
    # "one objective" (1) vs "both realms" (2).
    train_stepper, coupled_data = _objective_stepper_and_batch(
        ocean_n_steps=1, atmos_n_steps=1
    )
    train_stepper.set_eval()
    train_stepper.seed_eval(0)
    optimization = Mock(wraps=NullOptimization())
    stepped = train_stepper.train_on_batch(
        data=coupled_data.data,
        optimization=optimization,
        evaluate_all_steps=True,
    )
    assert len(optimization.accumulate_loss.call_args_list) == 1
    # ...yet per-step diagnostic metrics are produced for BOTH realms.
    assert any("_step_" in k for k in stepped.ocean.metrics)
    assert any("_step_" in k for k in stepped.atmosphere.metrics)

    def _eval_sequence():
        train_stepper.set_eval()
        train_stepper.seed_eval(0)
        seq = []
        for _ in range(12):
            train_stepper.train_on_batch(
                data=coupled_data.data,
                optimization=NullOptimization(),
                evaluate_all_steps=True,
            )
            seq.append(_batch_objective(train_stepper))
        return seq

    first = _eval_sequence()
    second = _eval_sequence()
    assert first == second
    assert set(first) == {"ocean", "atmosphere"}


@pytest.mark.parametrize("evaluate_all_steps", [False, True])
def test_train_on_batch_evaluate_all_steps_with_stochastic_n_steps(
    evaluate_all_steps,
):
    """Sparse vs. dense per-realm per-step metrics under stochastic n_steps.

    The atmosphere samples its per-batch step count; with
    evaluate_all_steps=False only the sampled contiguous step range carries
    metrics (varying across batches), while True yields metrics for every
    available step in every batch. The ocean has no sampler, so its metrics
    are dense either way.
    """
    from fme.ace.stepper.time_length_probabilities import (
        TimeLengthProbabilities,
        TimeLengthProbability,
    )

    torch.manual_seed(0)
    train_stepper_config = CoupledTrainStepperConfig(
        n_coupled_steps=2,
        ocean=ComponentTrainingConfig(loss=StepLossConfig(type="MSE")),
        atmosphere=ComponentTrainingConfig(
            loss=StepLossConfig(type="MSE"),
            n_steps=TimeLengthProbabilities(
                outcomes=[
                    TimeLengthProbability(steps=1, probability=0.5),
                    TimeLengthProbability(steps=4, probability=0.5),
                ]
            ),
        ),
    )
    train_stepper, coupled_data, _, _ = get_train_stepper_and_batch(
        train_stepper_config=train_stepper_config,
        ocean_in_names=["sst", "mask_0"],
        ocean_out_names=["sst"],
        atmosphere_in_names=["surface_temperature", "ocean_fraction"],
        atmosphere_out_names=["surface_temperature"],
        n_forward_times_ocean=2,
        n_forward_times_atmosphere=4,
        n_samples=3,
    )
    train_stepper.set_eval()
    train_stepper.seed_eval(0)

    ocean_key_sets = []
    atmos_key_sets = []
    for _ in range(12):
        stepped = train_stepper.train_on_batch(
            data=coupled_data.data,
            optimization=NullOptimization(),
            evaluate_all_steps=evaluate_all_steps,
        )
        ocean_key_sets.append({k for k in stepped.ocean.metrics if "_step_" in k})
        atmos_key_sets.append({k for k in stepped.atmosphere.metrics if "_step_" in k})

    dense_ocean = {f"loss/ocean_step_{step}" for step in range(2)}
    dense_atmos = {f"loss/atmosphere_step_{step}" for step in range(4)}
    assert all(keys == dense_ocean for keys in ocean_key_sets)
    if evaluate_all_steps:
        assert all(keys == dense_atmos for keys in atmos_key_sets)
    else:
        assert {len(keys) for keys in atmos_key_sets} == {1, 4}
        for keys in atmos_key_sets:
            assert keys == {f"loss/atmosphere_step_{step}" for step in range(len(keys))}


def test_output_only_sst_is_carried_in_the_ocean_state():
    """sst as an ocean diagnostic (output-only, like the hybrid ocean with SST
    diagnosed from the top layer) still forces the atmosphere: the coupled
    state carries it at the initial condition, through training, and in the
    state returned after a prediction window."""
    train_stepper, coupled_data, config, dataset_info = get_train_stepper_and_batch(
        ocean_in_names=["thetao_0", "mask_0"],
        ocean_out_names=["thetao_0", "sst"],
        atmosphere_in_names=["surface_temperature", "ocean_fraction"],
        atmosphere_out_names=["surface_temperature"],
        n_forward_times_ocean=2,
        n_forward_times_atmosphere=4,
        n_samples=2,
    )
    assert "sst" not in config.ocean.stepper.prognostic_names
    assert config.ocean_ic_names == ["sst", "thetao_0"]
    output = train_stepper.train_on_batch(
        data=coupled_data.data, optimization=NullOptimization()
    )
    assert "sst" in output.ocean.gen_data
    coupler = config.get_stepper(dataset_info)
    ic = coupled_data.data.get_start(config.get_prognostic_state_data_requirements())
    assert "sst" in ic.ocean_data.as_batch_data().data
    _, state = coupler.predict_paired(initial_condition=ic, forcing=coupled_data.data)
    assert set(state.ocean_data.as_batch_data().data) == {"sst", "thetao_0"}


class _SteppedOffsetCorrection:
    """Adds ``offset + k * increment`` to one named field on its k-th call
    (k = 0, 1, ...), returning only that field.
    """

    def __init__(self, name: str, offset: float, increment: float):
        self._name = name
        self._offset = offset
        self._increment = increment
        self._n_calls = 0

    def __call__(
        self,
        input_data: TensorMapping,
        gen_data: TensorMapping,
        forcing_data: TensorMapping,
        corrector_state: CorrectorState | None,
    ) -> tuple[dict, CorrectorState | None]:
        offset = self._offset + self._n_calls * self._increment
        self._n_calls += 1
        return {self._name: gen_data[self._name] + offset}, corrector_state


def _get_coupler_and_ic_for_step_diagnostics(
    ocean_offset: float | None,
    atmosphere_offset: float | None,
    n_forward_times_ocean: int = 2,
    n_forward_times_atmosphere: int = 4,
    n_samples: int = 2,
    offset_increment: float = 0.0,
):
    """Build a coupler and initial condition for step-diagnostics tests,
    injecting an offset corrector on each realm whose offset is not None;
    the offset grows by ``offset_increment`` per step. The atmosphere
    corrector targets "a_prog" rather than the prescribed
    surface-temperature variable, which the SST prescription (running
    after the corrector) forbids.
    """
    coupler, coupled_data, _, _ = get_stepper_and_batch(
        ocean_in_names=["sst", "mask_0"],
        ocean_out_names=["sst"],
        atmosphere_in_names=["a_prog", "surface_temperature", "ocean_fraction"],
        atmosphere_out_names=["a_prog", "surface_temperature"],
        n_forward_times_ocean=n_forward_times_ocean,
        n_forward_times_atmosphere=n_forward_times_atmosphere,
        n_samples=n_samples,
    )
    if ocean_offset is not None:
        assert isinstance(coupler.ocean._step_obj, SingleModuleStep)
        coupler.ocean._step_obj._corrector = CorrectionSequence(
            [_SteppedOffsetCorrection("sst", ocean_offset, offset_increment)]
        )
    if atmosphere_offset is not None:
        assert isinstance(coupler.atmosphere._step_obj, SingleModuleStep)
        coupler.atmosphere._step_obj._corrector = CorrectionSequence(
            [_SteppedOffsetCorrection("a_prog", atmosphere_offset, offset_increment)]
        )
    data = coupled_data.data
    ic = CoupledPrognosticState(
        ocean_data=data.ocean_data.get_start(
            coupler.ocean.prognostic_names, n_ic_timesteps=1
        ),
        atmosphere_data=data.atmosphere_data.get_start(
            coupler.atmosphere.prognostic_names, n_ic_timesteps=1
        ),
    )
    return coupler, data, ic


@pytest.mark.parametrize("corrected_realm", ["ocean", "atmosphere"])
def test_predict_paired_attaches_step_diagnostics_for_corrected_realm(
    corrected_realm: str,
):
    offset = 1.5
    coupler, data, ic = _get_coupler_and_ic_for_step_diagnostics(
        ocean_offset=offset if corrected_realm == "ocean" else None,
        atmosphere_offset=offset if corrected_realm == "atmosphere" else None,
    )
    paired_data, _ = coupler.predict_paired(initial_condition=ic, forcing=data)
    if corrected_realm == "ocean":
        corrected, silent = paired_data.ocean_data, paired_data.atmosphere_data
        name, n_steps = "sst", 2
    else:
        corrected, silent = paired_data.atmosphere_data, paired_data.ocean_data
        name, n_steps = "a_prog", 4
    assert silent.step_diagnostics is None
    assert corrected.step_diagnostics is not None
    assert set(corrected.step_diagnostics.delta) == {name}
    delta = corrected.step_diagnostics.delta[name]
    # forward-step aligned with that realm's prediction series
    assert delta.shape == corrected.prediction[name].shape
    assert delta.shape[1] == n_steps
    torch.testing.assert_close(delta, torch.full_like(delta, offset))


def test_predict_paired_step_diagnostics_both_realms():
    ocean_offset, atmosphere_offset = 1.5, -0.5
    coupler, data, ic = _get_coupler_and_ic_for_step_diagnostics(
        ocean_offset=ocean_offset,
        atmosphere_offset=atmosphere_offset,
    )
    paired_data, _ = coupler.predict_paired(initial_condition=ic, forcing=data)
    ocean_diagnostics = paired_data.ocean_data.step_diagnostics
    atmos_diagnostics = paired_data.atmosphere_data.step_diagnostics
    assert ocean_diagnostics is not None
    assert atmos_diagnostics is not None
    ocean_delta = ocean_diagnostics.delta["sst"]
    atmos_delta = atmos_diagnostics.delta["a_prog"]
    # each realm's own step count: outer ocean steps vs inner atmosphere steps
    assert ocean_delta.shape[1] == 2
    assert atmos_delta.shape[1] == 4
    torch.testing.assert_close(ocean_delta, torch.full_like(ocean_delta, ocean_offset))
    torch.testing.assert_close(
        atmos_delta, torch.full_like(atmos_delta, atmosphere_offset)
    )


def test_predict_paired_step_diagnostics_follow_step_order():
    ocean_offset, atmosphere_offset, increment = 1.5, -0.5, 0.25
    n_steps = {"ocean": 2, "atmosphere": 4}
    coupler, data, ic = _get_coupler_and_ic_for_step_diagnostics(
        ocean_offset=ocean_offset,
        atmosphere_offset=atmosphere_offset,
        n_forward_times_ocean=n_steps["ocean"],
        n_forward_times_atmosphere=n_steps["atmosphere"],
        offset_increment=increment,
    )
    paired_data, _ = coupler.predict_paired(initial_condition=ic, forcing=data)
    for realm, realm_data, name, offset in [
        ("ocean", paired_data.ocean_data, "sst", ocean_offset),
        ("atmosphere", paired_data.atmosphere_data, "a_prog", atmosphere_offset),
    ]:
        assert realm_data.step_diagnostics is not None
        delta = realm_data.step_diagnostics.delta[name]
        assert delta.shape[1] == n_steps[realm]
        for t in range(n_steps[realm]):
            torch.testing.assert_close(
                delta[:, t],
                torch.full_like(delta[:, t], offset + t * increment),
                msg=f"{realm} step {t}",
            )


def test_predict_attaches_step_diagnostics():
    # CoupledStepper.predict has no production call sites today (only
    # predict_paired is used), but _predict now serves both and the attach
    # ordering (after get_end) is easy to break.
    offset = 2.0
    coupler, data, ic = _get_coupler_and_ic_for_step_diagnostics(
        ocean_offset=offset, atmosphere_offset=None
    )
    prediction, prognostic_state = coupler.predict(initial_condition=ic, forcing=data)
    assert prediction.ocean_data.step_diagnostics is not None
    delta = prediction.ocean_data.step_diagnostics.delta["sst"]
    torch.testing.assert_close(delta, torch.full_like(delta, offset))
    assert prediction.atmosphere_data.step_diagnostics is None
    # the prognostic state is taken before the attach and stays usable
    ocean_end = prognostic_state.ocean_data.as_batch_data()
    assert ocean_end.n_timesteps == 1
    assert set(ocean_end.data) == set(coupler.ocean.prognostic_names)


def test_predict_paired_without_corrector_has_no_step_diagnostics():
    coupler, data, ic = _get_coupler_and_ic_for_step_diagnostics(
        ocean_offset=None, atmosphere_offset=None
    )
    paired_data, _ = coupler.predict_paired(initial_condition=ic, forcing=data)
    assert paired_data.ocean_data.step_diagnostics is None
    assert paired_data.atmosphere_data.step_diagnostics is None


def test_predict_paired_step_diagnostics_zero_for_unchanged_variable():
    # a corrector that declares a name but leaves it unchanged still yields a
    # non-None series of exact zeros (declared-names semantics)
    coupler, data, ic = _get_coupler_and_ic_for_step_diagnostics(
        ocean_offset=0.0, atmosphere_offset=None
    )
    paired_data, _ = coupler.predict_paired(initial_condition=ic, forcing=data)
    ocean_diagnostics = paired_data.ocean_data.step_diagnostics
    assert ocean_diagnostics is not None
    delta = ocean_diagnostics.delta["sst"]
    torch.testing.assert_close(delta, torch.zeros_like(delta))


def test_prediction_generator_yields_corrector_diagnostics():
    ocean_offset, atmosphere_offset = 1.5, -0.5
    coupler, data, ic = _get_coupler_and_ic_for_step_diagnostics(
        ocean_offset=ocean_offset,
        atmosphere_offset=atmosphere_offset,
    )
    predictions = list(coupler.get_prediction_generator(ic, data, NullOptimization()))
    assert {x.realm for x in predictions} == {"ocean", "atmosphere"}
    for prediction in predictions:
        if prediction.realm == "ocean":
            name, offset = "sst", ocean_offset
        else:
            name, offset = "a_prog", atmosphere_offset
        delta = prediction.corrector_diagnostics.delta[name]
        torch.testing.assert_close(delta, torch.full_like(delta, offset))


def _trainable_train_stepper_and_batch(seed: int = 0):
    torch.manual_seed(seed)
    return get_train_stepper_and_batch(
        ocean_in_names=["sst"],
        ocean_out_names=["sst"],
        atmosphere_in_names=["surface_temperature", "ocean_fraction"],
        atmosphere_out_names=["surface_temperature"],
        n_forward_times_ocean=1,
        n_forward_times_atmosphere=2,
        n_samples=2,
        ocean_builder=ModuleSelector(
            type="prebuilt", config={"module": torch.nn.Conv2d(1, 1, 1)}
        ),
        atmosphere_builder=ModuleSelector(
            type="prebuilt", config={"module": torch.nn.Conv2d(2, 1, 1)}
        ),
    )


def test_optimization_modules_cover_modules():
    train_stepper, _, _, _ = _trainable_train_stepper_and_batch()
    optimization_modules = train_stepper.optimization_modules
    assert list(optimization_modules) == ["atmosphere", "ocean"]
    flat_ids = [
        id(p)
        for component in optimization_modules.values()
        for p in component.parameters()
    ]
    assert len(flat_ids) > 0
    assert flat_ids == [id(p) for p in train_stepper.modules.parameters()]


def test_single_form_optimization_unchanged():
    results = []
    for use_optimization_modules in (True, False):
        train_stepper, coupled_data, _, _ = _trainable_train_stepper_and_batch()
        modules = (
            train_stepper.optimization_modules
            if use_optimization_modules
            else train_stepper.modules
        )
        optimization = OptimizationConfig(optimizer_type="AdamW", lr=0.01).build(
            modules, max_epochs=1
        )
        for _ in range(2):
            train_stepper.train_on_batch(
                data=coupled_data.data, optimization=optimization
            )
        results.append(
            (
                optimization.optimizer.state_dict(),
                [p.detach().clone() for p in train_stepper.modules.parameters()],
            )
        )
    (state_a, params_a), (state_b, params_b) = results
    assert len(state_a["state"]) > 0
    assert state_a["param_groups"] == state_b["param_groups"]
    assert state_a["state"].keys() == state_b["state"].keys()
    for param_id in state_a["state"]:
        for key, value in state_a["state"][param_id].items():
            torch.testing.assert_close(value, state_b["state"][param_id][key])
    assert len(params_a) > 0
    for param_a, param_b in zip(params_a, params_b):
        torch.testing.assert_close(param_a, param_b)


# Joint pairs
# ---------------------------------------------------------------------------
# n_inner_steps = 2 (OCEAN_TIMEDELTA / ATMOS_TIMEDELTA), n_coupled_steps = 2.
# [i_O, i_A] = [1, 2]: ocean later; [1, 3], [1, 4]: atmosphere later.
_OCEAN_LATER = [1, 2]
_ATMOS_LATER_FIRST_IN_WINDOW = [1, 3]
_ATMOS_LATER = [1, 4]


def _joint_stepper_and_batch(
    joint_pairs,
    objective_per_batch: ObjectivePerBatchConfig | None = ObjectivePerBatchConfig(
        joint=1.0
    ),
    ocean_loss_weight: float = 1.0,
    atmosphere_loss_weight: float = 1.0,
    atmosphere_n_steps: int | None = None,
    seed: int = 0,
    joint_ablation: str = "none",
):
    """Trainable stepper with an atmosphere output (a_flux) forcing the ocean,
    so both pair edges exist."""
    torch.manual_seed(seed)
    train_stepper_config = CoupledTrainStepperConfig(
        n_coupled_steps=2,
        ocean=_mse_component(loss_weight=ocean_loss_weight),
        atmosphere=_mse_component(
            loss_weight=atmosphere_loss_weight, n_steps=atmosphere_n_steps
        ),
        joint_pairs=joint_pairs,
        objective_per_batch=objective_per_batch,
        joint_ablation=joint_ablation,  # type: ignore[arg-type]
    )
    train_stepper, coupled_data, _, _ = get_train_stepper_and_batch(
        train_stepper_config=train_stepper_config,
        ocean_in_names=["sst", "a_flux"],
        ocean_out_names=["sst"],
        atmosphere_in_names=["surface_temperature", "ocean_fraction"],
        atmosphere_out_names=["surface_temperature", "a_flux"],
        n_forward_times_ocean=2,
        n_forward_times_atmosphere=4,
        n_samples=2,
        ocean_builder=ModuleSelector(
            type="prebuilt", config={"module": torch.nn.Conv2d(2, 1, 1)}
        ),
        atmosphere_builder=ModuleSelector(
            type="prebuilt", config={"module": torch.nn.Conv2d(2, 2, 1)}
        ),
    )
    return train_stepper, coupled_data


def _build_optimization(train_stepper, use_gradient_accumulation: bool):
    return OptimizationConfig(
        lr=0.0, use_gradient_accumulation=use_gradient_accumulation
    ).build(train_stepper.modules, max_epochs=1)


def _component_grads(train_stepper, coupled_data, optimization):
    """Per-component parameter gradients after one train_on_batch."""
    with patch.object(optimization.optimizer, "zero_grad"):
        train_stepper.train_on_batch(data=coupled_data.data, optimization=optimization)
    return {
        realm: torch.cat(
            [
                torch.zeros_like(p).flatten() if p.grad is None else p.grad.flatten()
                for p in modules.parameters()
            ]
        )
        for realm, modules in train_stepper.optimization_modules.items()
    }


def _has_path(output: torch.Tensor, params: list[torch.Tensor]) -> bool:
    """Whether ``output`` has a nonzero gradient path to any of ``params``."""
    if not output.requires_grad:
        return False
    grads = torch.autograd.grad(
        output.sum(), params, retain_graph=True, allow_unused=True
    )
    return any(g is not None and g.abs().sum() > 0 for g in grads)


@pytest.mark.parametrize("use_gradient_accumulation", [True, False])
@pytest.mark.parametrize(
    "pair, earlier, later",
    [
        (_OCEAN_LATER, "atmosphere", "ocean"),
        (_ATMOS_LATER, "ocean", "atmosphere"),
    ],
)
def test_joint_pair_cross_component_gradient(
    pair, earlier, later, use_gradient_accumulation
):
    def _grads(later_loss_weight: float):
        train_stepper, coupled_data = _joint_stepper_and_batch(
            [pair],
            ocean_loss_weight=later_loss_weight if later == "ocean" else 1.0,
            atmosphere_loss_weight=later_loss_weight if later == "atmosphere" else 1.0,
        )
        optimization = _build_optimization(train_stepper, use_gradient_accumulation)
        return _component_grads(train_stepper, coupled_data, optimization)

    joint = _grads(later_loss_weight=1.0)
    earlier_alone = _grads(later_loss_weight=0.0)  # L_joint = L_earlier
    assert joint[later].abs().sum() > 0
    assert earlier_alone[earlier].abs().sum() > 0
    assert not torch.allclose(joint[earlier], earlier_alone[earlier])


def test_joint_ablation_ocean_later():
    # The ablations act on the gradient-accumulation detaches, so they need
    # use_gradient_accumulation (as every joint-pairs training config has).
    use_gradient_accumulation = True

    def _grads(joint_ablation: str, ocean_loss_weight: float = 1.0):
        train_stepper, coupled_data = _joint_stepper_and_batch(
            [_OCEAN_LATER],
            joint_ablation=joint_ablation,
            ocean_loss_weight=ocean_loss_weight,
        )
        optimization = _build_optimization(train_stepper, use_gradient_accumulation)
        return _component_grads(train_stepper, coupled_data, optimization)

    full = _grads("none")
    atmosphere_alone = _grads("none", ocean_loss_weight=0.0)  # L_joint = L_A
    # no_cross_gradient: the atmosphere sees its own step loss only, the ocean
    # its own step loss only.
    no_cross = _grads("no_cross_gradient")
    assert torch.allclose(no_cross["atmosphere"], atmosphere_alone["atmosphere"])
    assert not torch.allclose(no_cross["atmosphere"], full["atmosphere"])
    assert torch.allclose(no_cross["ocean"], full["ocean"])
    # no_atmosphere_loss: the atmosphere sees the ocean step loss across the
    # edge only, so full = atmosphere-alone + this.
    no_atmos_loss = _grads("no_atmosphere_loss")
    assert no_atmos_loss["atmosphere"].abs().sum() > 0
    assert torch.allclose(
        no_atmos_loss["atmosphere"] + atmosphere_alone["atmosphere"],
        full["atmosphere"],
        atol=1e-6,
    )
    assert torch.allclose(no_atmos_loss["ocean"], full["ocean"])


@pytest.mark.parametrize("pair", [_OCEAN_LATER, _ATMOS_LATER])
def test_joint_pair_with_schedules_accumulation(pair):
    # objective_per_batch absent: every schedule step (including the steps next
    # to the pair) is optimized beside L_joint.
    train_stepper, coupled_data = _joint_stepper_and_batch(
        [pair], objective_per_batch=None
    )
    optimization = _build_optimization(train_stepper, use_gradient_accumulation=True)
    grads = _component_grads(train_stepper, coupled_data, optimization)
    assert all(g.abs().sum() > 0 for g in grads.values())


def test_joint_pair_per_component_optimizers():
    train_stepper, coupled_data = _joint_stepper_and_batch([_ATMOS_LATER])
    configs = {
        key: OptimizationConfig(lr=0.01, use_gradient_accumulation=True)
        for key in train_stepper.optimization_modules
    }
    optimization = Mock(
        wraps=build_optimization_dict(
            configs, train_stepper.optimization_modules, max_epochs=1
        )
    )
    before = {
        realm: [p.detach().clone() for p in modules.parameters()]
        for realm, modules in train_stepper.optimization_modules.items()
    }
    train_stepper.train_on_batch(data=coupled_data.data, optimization=optimization)
    assert optimization.accumulate_loss.call_count == 1
    for realm, modules in train_stepper.optimization_modules.items():
        assert any(
            not torch.equal(p_before, p_after)
            for p_before, p_after in zip(before[realm], modules.parameters())
        ), realm


def test_joint_pair_ocean_later_only_pair_step_attached():
    # Schedules optimize every step, so every atmosphere step runs with grad;
    # only the pair step stays attached in the ocean forcing mean.
    train_stepper, coupled_data = _joint_stepper_and_batch(
        [_OCEAN_LATER], objective_per_batch=None
    )
    atmosphere_params = list(train_stepper.atmosphere.modules.parameters())
    coupler = train_stepper._stepper
    attached = []
    original = coupler._get_ocean_forcings

    def _record(ocean_data, atmos_gen, atmos_forcings):
        a_flux = atmos_gen["a_flux"]
        attached.append(
            [_has_path(a_flux[:, i], atmosphere_params) for i in range(a_flux.shape[1])]
        )
        return original(ocean_data, atmos_gen, atmos_forcings)

    optimization = _build_optimization(train_stepper, use_gradient_accumulation=True)
    with patch.object(coupler, "_get_ocean_forcings", side_effect=_record):
        train_stepper.train_on_batch(data=coupled_data.data, optimization=optimization)
    # window 0 holds atmosphere steps 0, 1; the pair step is 1 (i_A = 2)
    assert attached == [[False, True], [False, False]]


@pytest.mark.parametrize(
    "pair, objective_per_batch",
    [
        (_ATMOS_LATER_FIRST_IN_WINDOW, None),
        (_ATMOS_LATER, None),
        # joint only: the window's first step (atmosphere step 2) runs no_grad
        (_ATMOS_LATER, ObjectivePerBatchConfig(joint=1.0)),
    ],
)
def test_joint_pair_atmos_later_only_pair_step_reads_attached_ocean(
    pair, objective_per_batch
):
    train_stepper, coupled_data = _joint_stepper_and_batch(
        [pair], objective_per_batch=objective_per_batch
    )
    ocean_params = list(train_stepper.ocean.modules.parameters())
    coupler = train_stepper._stepper
    original = coupler.get_prediction_generator
    original_prescribe = coupler._prescribe_ic_sst
    paths: dict[int, bool] = {}
    ic_sst_paths: list[bool] = []

    def _record(*args, **kwargs):
        for step in original(*args, **kwargs):
            if step.realm == "atmosphere":
                paths[step.step] = _has_path(
                    step.data["surface_temperature"], ocean_params
                )
            yield step

    def _record_ic_sst(atmos_ic_state, forcing_ic_batch):
        prescribed = original_prescribe(atmos_ic_state, forcing_ic_batch)
        ic_sst = prescribed.as_batch_data().data["surface_temperature"]
        ic_sst_paths.append(_has_path(ic_sst, ocean_params))
        return prescribed

    optimization = _build_optimization(train_stepper, use_gradient_accumulation=True)
    with (
        patch.object(coupler, "get_prediction_generator", side_effect=_record),
        patch.object(coupler, "_prescribe_ic_sst", side_effect=_record_ic_sst),
    ):
        train_stepper.train_on_batch(data=coupled_data.data, optimization=optimization)
    pair_step = pair[1] - 1
    assert paths == {step: step == pair_step for step in range(4)}
    # one IC SST per window; only a pair step first in window 1 reads x_O(1)
    pair_first_in_window = pair_step % 2 == 0
    assert ic_sst_paths == [False, pair_first_in_window]


@pytest.mark.parametrize("pair", [_OCEAN_LATER, _ATMOS_LATER])
def test_joint_pair_single_backward(pair):
    train_stepper, coupled_data = _joint_stepper_and_batch([pair])
    optimization = Mock(
        wraps=_build_optimization(train_stepper, use_gradient_accumulation=True)
    )
    stepped = train_stepper.train_on_batch(
        data=coupled_data.data, optimization=optimization
    )
    (call,) = optimization.accumulate_loss.call_args_list
    l_ocean = stepped.ocean.metrics[f"loss/ocean_step_{pair[0] - 1}"]
    l_atmosphere = stepped.atmosphere.metrics[f"loss/atmosphere_step_{pair[1] - 1}"]
    torch.testing.assert_close(call.args[0].detach(), l_ocean + l_atmosphere)


def test_joint_pair_beyond_atmosphere_n_steps():
    train_stepper, coupled_data = _joint_stepper_and_batch(
        [_ATMOS_LATER], objective_per_batch=None, atmosphere_n_steps=1
    )
    stepper_config = train_stepper._stepper.config
    requirements = train_stepper._config.get_train_window_data_requirements(
        stepper_config
    )
    target_n = requirements.atmosphere_target_requirements.n_timesteps
    assert target_n == 5  # i_A = 4 plus the IC
    # NaN-pad target variables past the horizon, as the training loader does
    atmosphere_data = coupled_data.data.atmosphere_data
    forcing_names = set(stepper_config.atmosphere_forcing_exogenous_names)
    padded = {}
    for name, tensor in atmosphere_data.data.items():
        padded[name] = tensor.clone()
        if name not in forcing_names:
            padded[name][:, target_n:] = float("nan")
    padded_data = CoupledBatchData(
        ocean_data=coupled_data.data.ocean_data,
        atmosphere_data=BatchData.new_on_device(
            data=padded,
            time=atmosphere_data.time,
            labels=atmosphere_data.labels,
            horizontal_dims=list(atmosphere_data.horizontal_dims),
        ),
    )
    stepped = train_stepper.train_on_batch(
        data=padded_data, optimization=NullOptimization()
    )
    assert "loss/atmosphere_step_3" in stepped.atmosphere.metrics
    assert torch.isfinite(stepped.total_metrics["loss"])


@pytest.mark.parametrize("evaluate_all_steps", [True, False])
def test_joint_pair_validation_loss_reproducible(evaluate_all_steps):
    train_stepper, coupled_data = _joint_stepper_and_batch(
        [_OCEAN_LATER, _ATMOS_LATER],
        objective_per_batch=ObjectivePerBatchConfig(joint=1.0),
    )

    def _eval_sequence():
        train_stepper.set_eval()
        train_stepper.seed_eval(0)
        sequence = []
        for _ in range(8):
            with torch.no_grad():
                stepped = train_stepper.train_on_batch(
                    data=coupled_data.data,
                    optimization=NullOptimization(),
                    evaluate_all_steps=evaluate_all_steps,
                )
            pair = train_stepper._loss.joint_pair
            assert pair is not None
            assert f"loss/ocean_step_{pair.ocean_step}" in stepped.ocean.metrics
            assert (
                f"loss/atmosphere_step_{pair.atmosphere_step}"
                in stepped.atmosphere.metrics
            )
            sequence.append((pair, stepped.total_metrics["loss"].item()))
        return sequence

    first = _eval_sequence()
    second = _eval_sequence()
    assert first == second
    assert len({pair for pair, _ in first}) == 2


@pytest.mark.parametrize(
    "pair", [_OCEAN_LATER, _ATMOS_LATER_FIRST_IN_WINDOW, _ATMOS_LATER]
)
def test_joint_pair_split_window_matches_unsplit(pair):
    # The pair changes only the graph: predictions and checkpoint step numbers
    # match a run without joint_pairs.
    def _run(joint_pairs):
        train_stepper, coupled_data = _joint_stepper_and_batch(
            joint_pairs, objective_per_batch=None
        )
        optimization = Mock(wraps=NullOptimization())
        stepped = train_stepper.train_on_batch(
            data=coupled_data.data, optimization=optimization
        )
        steps = [call.kwargs["step"] for call in optimization.checkpoint.call_args_list]
        return stepped, steps

    with_pair, with_pair_steps = _run([pair])
    without_pair, without_pair_steps = _run(None)
    assert with_pair_steps == without_pair_steps
    for realm in ("ocean", "atmosphere"):
        expected = getattr(without_pair, realm).gen_data
        actual = getattr(with_pair, realm).gen_data
        assert actual.keys() == expected.keys()
        for name in expected:
            torch.testing.assert_close(actual[name], expected[name])
