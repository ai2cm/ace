import dataclasses
import datetime

import pytest
import torch

import fme
from fme.core.atmosphere_data import AtmosphereData
from fme.core.coordinates import (
    HybridSigmaPressureCoordinate,
    LatLonCoordinates,
    NullVerticalCoordinate,
)
from fme.core.corrector.atmosphere import AtmosphereCorrectorConfig, EnergyBudgetConfig
from fme.core.dataset_info import DatasetInfo
from fme.core.humidity import layer_mean_pressure, saturation_specific_humidity
from fme.core.normalizer import NetworkAndLossNormalizationConfig, NormalizationConfig
from fme.core.registry import ModuleSelector
from fme.core.step.args import StepArgs
from fme.core.step.derived_outputs import (
    DerivedOutputsConfig,
    QFromRelativeHumidityConfig,
)
from fme.core.step.multi_call import MultiCallConfig, MultiCallStepConfig
from fme.core.step.single_module import (
    SingleModuleStep,
    SingleModuleStepConfig,
    step_with_adjustments,
)
from fme.core.step.step import StepSelector
from fme.core.testing import get_dataset_info
from fme.core.typing_ import TensorDict

N_LAYERS = 8
IMG_SHAPE = (8, 16)
TIMESTEP = datetime.timedelta(hours=6)
FLUX_NAMES = [
    "PRATEsfc",
    "LHTFLsfc",
    "SHTFLsfc",
    "ULWRFsfc",
    "ULWRFtoa",
    "DLWRFsfc",
    "DSWRFsfc",
    "USWRFtoa",
    "USWRFsfc",
    "tendency_of_total_water_path_due_to_advection",
]
FORCING_NAMES = ["DSWRFtoa", "HGTsfc"]
# (mean, std) giving physically plausible fields from O(1) network outputs
STATS = {
    "air_temperature_": (260.0, 10.0),
    "relative_humidity_": (0.6, 0.3),
    "specific_total_water_": (0.004, 0.002),
    "PRESsfc": (1.0e5, 1.0e3),
    "PRATEsfc": (3.0e-5, 1.0e-5),
    "LHTFLsfc": (80.0, 20.0),
    "SHTFLsfc": (20.0, 10.0),
    "ULWRFsfc": (390.0, 20.0),
    "ULWRFtoa": (240.0, 20.0),
    "DLWRFsfc": (340.0, 20.0),
    "DSWRFsfc": (180.0, 50.0),
    "USWRFtoa": (100.0, 30.0),
    "USWRFsfc": (25.0, 10.0),
    "tendency_of_total_water_path_due_to_advection": (0.0, 1.0e-5),
    "DSWRFtoa": (340.0, 50.0),
    "HGTsfc": (300.0, 300.0),
}


def _stats(name: str) -> tuple[float, float]:
    for key, value in STATS.items():
        if name == key or (key.endswith("_") and name.startswith(key)):
            return value
    raise KeyError(name)


def _vertical_coordinate() -> HybridSigmaPressureCoordinate:
    return HybridSigmaPressureCoordinate(
        ak=torch.tensor(
            [0.0, 5000.0, 10000.0, 15000.0, 20000.0, 15000.0, 8000.0, 2000.0, 0.0]
        ),
        bk=torch.tensor([0.0, 0.0, 0.05, 0.15, 0.3, 0.5, 0.7, 0.9, 1.0]),
    ).to(fme.get_device())


def _dataset_info(vertical_coordinate=None) -> DatasetInfo:
    device = fme.get_device()
    return get_dataset_info(
        img_shape=IMG_SHAPE,
        vertical_coordinate=(
            _vertical_coordinate()
            if vertical_coordinate is None
            else vertical_coordinate
        ),
        horizontal_coordinate=LatLonCoordinates(
            lat=torch.linspace(-80.0, 80.0, IMG_SHAPE[0], device=device),
            lon=torch.linspace(0.0, 337.5, IMG_SHAPE[1], device=device),
        ),
        timestep=TIMESTEP,
        device=device,
    )


def _names(rh_levels: list[int]) -> tuple[list[str], list[str]]:
    moisture = [
        f"relative_humidity_{k}" if k in rh_levels else f"specific_total_water_{k}"
        for k in range(N_LAYERS)
    ]
    temperature = [f"air_temperature_{k}" for k in range(N_LAYERS)]
    prognostic = temperature + moisture + ["PRESsfc"]
    in_names = prognostic + FORCING_NAMES
    out_names = prognostic + FLUX_NAMES
    return in_names, out_names


def _normalization(names: list[str]) -> NetworkAndLossNormalizationConfig:
    return NetworkAndLossNormalizationConfig(
        network=NormalizationConfig(
            means={name: _stats(name)[0] for name in names},
            stds={name: _stats(name)[1] for name in names},
        )
    )


def _config(
    rh_levels: list[int],
    corrector: AtmosphereCorrectorConfig | None = None,
    derived: bool = True,
) -> SingleModuleStepConfig:
    in_names, out_names = _names(rh_levels)
    return SingleModuleStepConfig(
        builder=ModuleSelector(type="MLP", config={"hidden_dim": 8, "depth": 2}),
        in_names=in_names,
        out_names=out_names,
        normalization=_normalization(sorted(set(in_names + out_names))),
        corrector=corrector if corrector is not None else AtmosphereCorrectorConfig(),
        derived_outputs=(
            DerivedOutputsConfig(q_from_rh=QFromRelativeHumidityConfig(rh_levels))
            if derived
            else None
        ),
    )


def _get_step(config: SingleModuleStepConfig) -> SingleModuleStep:
    step = config.get_step(_dataset_info(), init_weights=lambda _: None)
    assert isinstance(step, SingleModuleStep)
    return step


def _physical_data(names, n_samples: int = 2) -> TensorDict:
    device = fme.get_device()
    result = {}
    for name in names:
        mean, std = _stats(name)
        result[name] = mean + std * torch.randn(n_samples, *IMG_SHAPE, device=device)
    return result


def _step_args(step: SingleModuleStep) -> StepArgs:
    return StepArgs(
        input=_physical_data(step.input_names),
        next_step_input_data=_physical_data(step.next_step_input_names),
        labels=None,
    )


def _q_from_rh(data, k: int) -> torch.Tensor:
    layer_pressure = layer_mean_pressure(_vertical_coordinate(), data["PRESsfc"])
    return data[f"relative_humidity_{k}"] * saturation_specific_humidity(
        data[f"air_temperature_{k}"], layer_pressure[..., k]
    )


FULL_CORRECTOR = AtmosphereCorrectorConfig(
    conserve_dry_air=True,
    zero_global_mean_moisture_advection=True,
    moisture_budget_correction="advection_and_precipitation",
    total_energy_budget_correction=EnergyBudgetConfig("constant_temperature"),
)


@pytest.mark.parametrize(
    "levels, match",
    [
        ([], "must not be empty"),
        ([0, 0], "must be unique"),
        ([-1], "non-negative"),
    ],
)
def test_q_from_rh_config_invalid_levels(levels, match):
    with pytest.raises(ValueError, match=match):
        QFromRelativeHumidityConfig(levels)


def _replace_names(config: SingleModuleStepConfig, **changes) -> dict:
    kwargs = {
        f.name: getattr(config, f.name) for f in dataclasses.fields(config) if f.init
    }
    kwargs.update(changes)
    return kwargs


@pytest.mark.parametrize(
    "edit, match",
    [
        (
            lambda i, o: (
                [n for n in i if n != "relative_humidity_0"]
                + ["specific_total_water_0"],
                o,
            ),
            "relative_humidity_0' in both in_names and out_names",
        ),
        (
            lambda i, o: (i, [n for n in o if n != "relative_humidity_0"]),
            "relative_humidity_0' in both in_names and out_names",
        ),
        (
            lambda i, o: (i + ["specific_total_water_0"], o),
            "must not be in in_names or out_names",
        ),
        (
            lambda i, o: (i, o + ["specific_total_water_0"]),
            "must not be in in_names or out_names",
        ),
        (
            lambda i, o: (i, [n for n in o if n != "air_temperature_0"]),
            "air_temperature_0' in out_names",
        ),
        (
            lambda i, o: (i, [n for n in o if n != "PRESsfc"]),
            "PRESsfc' in out_names",
        ),
    ],
)
def test_q_from_rh_config_invalid_names(edit, match):
    config = _config([0])
    in_names, out_names = edit(list(config.in_names), list(config.out_names))
    kwargs = _replace_names(config, in_names=in_names, out_names=out_names)
    with pytest.raises(ValueError, match=match):
        SingleModuleStepConfig(**kwargs)


def test_q_from_rh_config_rejects_force_positive_relative_humidity():
    with pytest.raises(ValueError, match="force_positive_names"):
        _config(
            [0],
            corrector=AtmosphereCorrectorConfig(
                force_positive_names=["relative_humidity_0"]
            ),
        )


def test_q_from_rh_requires_hybrid_sigma_pressure_coordinate():
    config = _config([0])
    dataset_info = _dataset_info(vertical_coordinate=NullVerticalCoordinate())
    with pytest.raises(ValueError, match="hybrid sigma-pressure"):
        config.get_step(dataset_info, init_weights=lambda _: None)


def test_q_from_rh_level_out_of_range():
    with pytest.raises(ValueError, match="out of range"):
        QFromRelativeHumidityConfig([N_LAYERS]).build(_vertical_coordinate())


@pytest.mark.parametrize("rh_levels", [[0], list(range(N_LAYERS))])
def test_q_from_rh_names(rh_levels: list[int]):
    config = _config(rh_levels)
    derived = {f"specific_total_water_{k}" for k in rh_levels}
    assert derived <= config.output_names
    assert derived <= config.diagnostic_names
    assert derived.isdisjoint(config.prognostic_names)
    assert derived.isdisjoint(config.loss_names)
    assert derived.isdisjoint(config._normalize_names)
    assert derived.isdisjoint(config.get_loss_normalizer().means)
    step = _get_step(config)
    assert derived.isdisjoint(step.normalizer.means)
    assert derived.isdisjoint(step.out_packer.names)


@pytest.mark.parametrize("rh_levels", [[0], list(range(N_LAYERS))])
def test_q_from_rh_output_without_corrector(rh_levels: list[int]):
    torch.manual_seed(0)
    step = _get_step(_config(rh_levels))
    output = step.step(_step_args(step)).output
    for k in range(N_LAYERS):
        assert f"specific_total_water_{k}" in output
    for k in rh_levels:
        torch.testing.assert_close(
            output[f"specific_total_water_{k}"], _q_from_rh(output, k)
        )
    # total water path is computable from the mixed RH/q output
    AtmosphereData(output, _vertical_coordinate()).total_water_path


@pytest.mark.parametrize("rh_levels", [[0], list(range(N_LAYERS))])
def test_q_from_rh_with_conserving_corrector(rh_levels: list[int]):
    torch.manual_seed(0)
    step = _get_step(_config(rh_levels, corrector=FULL_CORRECTOR))
    args = _step_args(step)
    result = step.step(args)
    output = result.output
    delta = result.corrector_diagnostics.delta
    # dry air and energy corrections modify PRESsfc and temperature, so every
    # level's relative humidity is written back
    assert "PRESsfc" in delta
    for k in rh_levels:
        rh_name = f"relative_humidity_{k}"
        q_name = f"specific_total_water_{k}"
        # q from the written-back RH reproduces the corrected q
        torch.testing.assert_close(output[q_name], _q_from_rh(output, k))
        # the reported RH delta is exactly written-back minus network RH
        assert rh_name in delta
        assert q_name not in delta  # the atmosphere corrector never edits q
    # the moisture budget holds with total water computed from the
    # written-back relative humidity
    vertical_coordinate = _vertical_coordinate()
    rebuilt = dict(output)
    for k in rh_levels:
        rebuilt[f"specific_total_water_{k}"] = _q_from_rh(output, k)
    input_data = dict(args.input)
    for k in rh_levels:
        input_data[f"specific_total_water_{k}"] = _q_from_rh(input_data, k)
    gen = AtmosphereData(rebuilt, vertical_coordinate)
    ic = AtmosphereData(input_data, vertical_coordinate)
    tendency = (gen.total_water_path - ic.total_water_path) / TIMESTEP.total_seconds()
    residual = tendency - (
        gen.evaporation_rate
        - gen.precipitation_rate
        + gen.tendency_of_total_water_path_due_to_advection
    )
    scale = gen.precipitation_rate.abs().mean()
    assert residual.abs().max() < 1e-4 * scale
    area_weighted_mean = _dataset_info().gridded_operations.area_weighted_mean
    # dry air is conserved relative to the input
    torch.testing.assert_close(
        area_weighted_mean(gen.surface_pressure_due_to_dry_air),
        area_weighted_mean(ic.surface_pressure_due_to_dry_air),
    )


def test_q_from_rh_delta_is_exact_for_written_back_rh():
    torch.manual_seed(0)
    step = _get_step(_config([0], corrector=FULL_CORRECTOR))
    args = _step_args(step)
    result = step.step(args)
    # Rerun without the corrector to recover the network's relative humidity;
    # the network is deterministic.
    step._corrector = AtmosphereCorrectorConfig().get_corrector(_dataset_info())
    network = step.step(args).output
    delta = result.corrector_diagnostics.delta
    for name, value in delta.items():
        torch.testing.assert_close(value, result.output[name] - network[name])
    assert "relative_humidity_0" in delta


def test_q_from_rh_force_positive_q_carries_into_rh():
    torch.manual_seed(0)
    config = _config(
        [0],
        corrector=AtmosphereCorrectorConfig(
            force_positive_names=["specific_total_water_0"]
        ),
    )
    step = _get_step(config)
    args = _step_args(step)
    # Make the network's relative humidity negative everywhere
    step.normalizer.means["relative_humidity_0"] = torch.tensor(
        -100.0, device=fme.get_device()
    )
    result = step.step(args)
    output = result.output
    assert (output["specific_total_water_0"] == 0).all()
    assert (output["relative_humidity_0"] == 0).all()
    assert "relative_humidity_0" in result.corrector_diagnostics.delta


def test_q_from_rh_untouched_level_keeps_network_rh():
    # A corrector modifying nothing that feeds q_0 leaves RH exactly as the
    # network produced it, with no delta.
    torch.manual_seed(0)
    config = _config(
        [0], corrector=AtmosphereCorrectorConfig(force_positive_names=["PRATEsfc"])
    )
    step = _get_step(config)
    args = _step_args(step)
    result = step.step(args)
    assert set(result.corrector_diagnostics.delta) == {"PRATEsfc"}
    step._corrector = AtmosphereCorrectorConfig().get_corrector(_dataset_info())
    network = step.step(args).output
    assert torch.equal(
        result.output["relative_humidity_0"], network["relative_humidity_0"]
    )


def test_q_from_rh_gradient_flows_to_relative_humidity_output():
    vertical_coordinate = _vertical_coordinate()
    q_from_rh = QFromRelativeHumidityConfig([0]).build(vertical_coordinate)
    names = ["relative_humidity_0", "air_temperature_0", "PRESsfc"]
    normalizer = _normalization(names).get_network_normalizer(names)
    device = fme.get_device()
    rh_norm = torch.zeros(2, *IMG_SHAPE, device=device, requires_grad=True)

    def network_calls(_):
        return {
            "relative_humidity_0": rh_norm,
            "air_temperature_0": torch.zeros(2, *IMG_SHAPE, device=device),
            "PRESsfc": torch.zeros(2, *IMG_SHAPE, device=device),
        }

    output = step_with_adjustments(
        input=_physical_data(names),
        next_step_input_data={},
        network_calls=network_calls,
        normalizer=normalizer,
        corrector=None,
        ocean=None,
        q_from_rh=q_from_rh,
    ).output
    output["specific_total_water_0"].sum().backward()
    assert rh_norm.grad is not None
    # d q / d rh_norm = q_sat * std(rh)
    expected = (
        saturation_specific_humidity(
            output["air_temperature_0"],
            layer_mean_pressure(vertical_coordinate, output["PRESsfc"])[..., 0],
        )
        * _stats("relative_humidity_")[1]
    )
    torch.testing.assert_close(rh_norm.grad, expected.detach())


def test_derived_outputs_config_state_round_trip():
    config = _config([0, 3])
    state = config.get_state()
    assert state["derived_outputs"] == {"q_from_rh": {"levels": [0, 3]}}
    selector = StepSelector(type="single_module", config=state)
    loaded = selector._step_config_instance
    assert isinstance(loaded, SingleModuleStepConfig)
    assert loaded.derived_outputs == config.derived_outputs
    assert loaded.output_names == config.output_names


def test_step_state_round_trip_reproduces_output():
    torch.manual_seed(0)
    config = _config([0], corrector=FULL_CORRECTOR)
    step = _get_step(config)
    args = _step_args(step)
    expected = step.step(args).output
    torch.manual_seed(1)
    new_step = StepSelector(type="single_module", config=config.get_state()).get_step(
        _dataset_info(), init_weights=lambda _: None
    )
    new_step.load_state(step.get_state())
    result = new_step.step(args).output
    assert set(result) == set(expected)
    for name in expected:
        torch.testing.assert_close(result[name], expected[name])


def test_default_derived_outputs_unchanged():
    config = _config([0], derived=False)
    # without the option the RH model has no specific_total_water_0 anywhere
    assert config.derived_outputs is None
    assert "derived_outputs" not in config.get_state()
    assert "specific_total_water_0" not in config.output_names
    assert config.loss_names == sorted(config.output_names)
    assert config._normalize_names == frozenset(
        set(config.in_names).union(config.out_names)
    )
    step = _get_step(config)
    output = step.step(_step_args(step)).output
    assert "specific_total_water_0" not in output


def _multi_call_config(
    rh_levels: list[int], output_names: list[str], include_multi_call_in_loss: bool
) -> MultiCallStepConfig:
    config = _config(rh_levels)
    # multi-called variants take their own stats in the loss normalizer
    network = config.normalization.network
    assert network is not None
    means, stds = dict(network.means), dict(network.stds)
    for name in output_names:
        if name in means:
            means[f"{name}_doubled"] = means[name]
            stds[f"{name}_doubled"] = stds[name]
    config.normalization = dataclasses.replace(
        config.normalization,
        network=dataclasses.replace(network, means=means, stds=stds),
    )
    return MultiCallStepConfig(
        wrapped_step=StepSelector(
            type="single_module", config=dataclasses.asdict(config)
        ),
        config=MultiCallConfig(
            forcing_name="DSWRFtoa",
            forcing_multipliers={"_doubled": 2.0},
            output_names=output_names,
        ),
        include_multi_call_in_loss=include_multi_call_in_loss,
    )


@pytest.mark.parametrize("include_multi_call_in_loss", [True, False])
def test_q_from_rh_multi_call_loss_names_exclude_derived(
    include_multi_call_in_loss: bool,
):
    config = _multi_call_config([0], ["ULWRFtoa"], include_multi_call_in_loss)
    assert "specific_total_water_0" in config.output_names
    assert "specific_total_water_0" not in config.loss_names
    assert ("ULWRFtoa_doubled" in config.loss_names) == include_multi_call_in_loss
    # every loss variable must be normalizable, or the loss packer fails
    assert set(config.loss_names) <= set(config.get_loss_normalizer().means)
    step = config.get_step(_dataset_info(), init_weights=lambda _: None)
    assert "specific_total_water_0" not in step.loss_names


def test_q_from_rh_multi_call_of_derived_output_raises():
    with pytest.raises(ValueError, match="not a loss variable of the wrapped step"):
        _multi_call_config([0], ["specific_total_water_0"], True)
