import math
from typing import Literal

import pytest
import torch

import fme
from fme.core.coordinates import HybridSigmaPressureCoordinate
from fme.core.normalizer import (
    NetworkAndLossNormalizationConfig,
    NormalizationConfig,
    StandardNormalizer,
)
from fme.core.registry import ModuleSelector
from fme.core.step.args import StepArgs
from fme.core.step.co2_band import (
    SPECTROSCOPIC_DECAY,
    CO2BandInputConfig,
    band_center_emission_pressure,
    co2_band_forcing,
    co2_band_olr,
    planck_flux_density,
)
from fme.core.step.single_module import SingleModuleStepConfig, step_with_adjustments
from fme.core.testing import get_dataset_info

AK = [1.0, 5119.9, 13881.3, 19343.5, 20087.1, 15596.7, 8880.5, 3057.3, 0.0]
BK = [0.0, 0.0, 0.0054, 0.0597, 0.2035, 0.4384, 0.6806, 0.8739, 1.0]
LAYER_TEMPERATURE = [215.0, 205.0, 215.0, 235.0, 255.0, 268.0, 278.0, 285.0]


def _column(co2: float, dtype=torch.float64):
    coordinate = HybridSigmaPressureCoordinate(
        ak=torch.tensor(AK, dtype=dtype), bk=torch.tensor(BK, dtype=dtype)
    )
    surface_pressure = torch.tensor([1.0e5], dtype=dtype)
    return dict(
        air_temperature=torch.tensor([LAYER_TEMPERATURE], dtype=dtype),
        surface_temperature=torch.tensor([288.0], dtype=dtype),
        interface_pressure=coordinate.interface_pressure(surface_pressure),
        co2_volume_mixing_ratio=torch.tensor([co2], dtype=dtype),
        band_half_width=100.0,
    )


def test_planck_flux_density_matches_reference_value():
    # pi * B(667.5 cm^-1, 288 K) computed independently
    value = planck_flux_density(torch.tensor(288.0, dtype=torch.float64))
    c1, c2, nu = 1.191042972e-16, 1.438776877e-2, 66750.0
    expected = math.pi * 100.0 * c1 * nu**3 / (math.exp(c2 * nu / 288.0) - 1.0)
    assert value.item() == pytest.approx(expected, rel=1e-12)
    assert 0.40 < value.item() < 0.42


def test_band_center_emission_pressure_is_in_the_stratosphere():
    # Jeevanjee et al. (2021) quote 16 hPa at 280 ppmv
    p0 = band_center_emission_pressure(torch.tensor(280e-6, dtype=torch.float64))
    assert 1500.0 < p0.item() < 1900.0


def test_doubling_forcing_matches_analytic_formula():
    flux_1x = co2_band_olr(**_column(280e-6))
    flux_2x = co2_band_olr(**_column(560e-6))
    surface = planck_flux_density(torch.tensor(288.0, dtype=torch.float64))
    top = planck_flux_density(torch.tensor(LAYER_TEMPERATURE[0], dtype=torch.float64))
    expected = 2.0 * SPECTROSCOPIC_DECAY * math.log(2.0) * (surface - top)
    forcing = (flux_1x - flux_2x).item()
    assert forcing == pytest.approx(expected.item(), rel=1e-10)
    assert 3.0 < forcing < 5.0


def _forcing_column(co2: float, air_temperature=LAYER_TEMPERATURE):
    column = _column(co2)
    column.pop("band_half_width")
    column["air_temperature"] = torch.tensor([air_temperature], dtype=torch.float64)
    return column


def test_forcing_matches_two_temperature_formula():
    # 280 and 560 ppmv both emit from within the top layer at band center
    forcing = co2_band_forcing(
        **_forcing_column(560e-6), reference_co2_volume_mixing_ratio=280e-6
    )
    surface = planck_flux_density(torch.tensor(288.0, dtype=torch.float64))
    top = planck_flux_density(torch.tensor(LAYER_TEMPERATURE[0], dtype=torch.float64))
    expected = 2.0 * SPECTROSCOPIC_DECAY * math.log(2.0) * (surface - top)
    assert forcing.item() == pytest.approx(expected.item(), rel=1e-10)


@pytest.mark.parametrize("co2", [10e-6, 140e-6, 280e-6, 1120e-6])
def test_forcing_is_the_reduction_in_band_flux_from_the_reference(co2: float):
    # 10 ppmv emits from the second layer, so the range spans an interface
    forcing = co2_band_forcing(
        **_forcing_column(co2), reference_co2_volume_mixing_ratio=280e-6
    )
    reduction = co2_band_olr(**_column(280e-6)) - co2_band_olr(**_column(co2))
    assert forcing.item() == pytest.approx(reduction.item(), abs=1e-10)
    if co2 == 280e-6:
        assert forcing.item() == 0.0


def test_forcing_ignores_temperatures_below_the_emission_pressures():
    changed = list(LAYER_TEMPERATURE)
    changed[1:] = [t + 5.0 for t in changed[1:]]
    kwargs = dict(reference_co2_volume_mixing_ratio=280e-6)
    base = co2_band_forcing(**_forcing_column(400e-6), **kwargs)
    perturbed = co2_band_forcing(**_forcing_column(400e-6, changed), **kwargs)
    assert perturbed.item() == base.item()


def test_flux_has_gradient_to_every_temperature():
    column = _column(400e-6)
    column["air_temperature"].requires_grad_(True)
    column["surface_temperature"].requires_grad_(True)
    co2_band_olr(**column).sum().backward()
    assert (column["air_temperature"].grad > 0).all()
    assert (column["surface_temperature"].grad > 0).all()


def test_flux_has_finite_gradients_with_zero_pressure_model_top():
    # the ERA5 coordinate has ak = bk = 0 at the top interface
    dtype = torch.float64
    coordinate = HybridSigmaPressureCoordinate(
        ak=torch.tensor([0.0] + AK[1:], dtype=dtype), bk=torch.tensor(BK, dtype=dtype)
    )
    surface_pressure = torch.tensor([1.0e5], dtype=dtype, requires_grad=True)
    column = _column(400e-6)
    column["air_temperature"].requires_grad_(True)
    column["interface_pressure"] = coordinate.interface_pressure(surface_pressure)
    flux = co2_band_olr(**column)
    flux.sum().backward()
    assert torch.isfinite(flux).all()
    assert torch.isfinite(surface_pressure.grad).all()
    assert surface_pressure.grad.abs().sum() > 0
    assert (column["air_temperature"].grad > 0).all()
    # the top interface is above p0, so its pressure does not change the flux
    torch.testing.assert_close(flux, co2_band_olr(**_column(400e-6)))


def test_flux_is_continuous_as_emission_pressure_crosses_an_interface():
    # p_0 equals the first interior interface (5119.9 Pa) near 33 ppmv
    p_interface = AK[1]
    co2 = 280e-6 * (band_center_emission_pressure(torch.tensor(280e-6)) ** 2).item()
    co2 /= p_interface**2
    below = co2_band_olr(**_column(co2 * (1 - 1e-6)))
    above = co2_band_olr(**_column(co2 * (1 + 1e-6)))
    assert below.item() == pytest.approx(above.item(), abs=1e-4)


def test_config_requires_inputs_to_be_in_names():
    config = CO2BandInputConfig(mean=50.0, std=10.0)
    with pytest.raises(ValueError, match="global_mean_co2"):
        config.validate_names(["surface_temperature", "PRESsfc"])
    coordinate = HybridSigmaPressureCoordinate(ak=torch.tensor(AK), bk=torch.tensor(BK))
    with pytest.raises(ValueError, match="air_temperature_0"):
        config.build(coordinate, ["global_mean_co2", "surface_temperature"])


def test_additional_channel_name_must_not_be_an_input():
    with pytest.raises(ValueError, match="co2_band_olr"):
        CO2BandInputConfig(mean=50.0, std=10.0).validate_names(
            ["global_mean_co2", "surface_temperature", "PRESsfc", "co2_band_olr"]
        )


def test_quantity_must_be_flux_or_forcing():
    with pytest.raises(ValueError, match="quantity"):
        CO2BandInputConfig(mean=50.0, std=10.0, quantity="forcings")  # type: ignore[arg-type]  # the invalid value is the point of the test


@pytest.mark.parametrize(
    "quantity, channel_name",
    [("flux", "co2_band_olr"), ("forcing", "co2_band_forcing")],
)
def test_step_gives_network_the_normalized_quantity_as_an_additional_channel(
    quantity: Literal["flux", "forcing"], channel_name: str
):
    coordinate = HybridSigmaPressureCoordinate(ak=torch.tensor(AK), bk=torch.tensor(BK))
    config = CO2BandInputConfig(
        mean=50.0, std=10.0, quantity=quantity, reference_co2=300e-6
    )
    names = [
        "global_mean_co2",
        "surface_temperature",
        "PRESsfc",
    ] + config.air_temperature_names(8)
    derived = config.build(coordinate, names)
    assert derived.extra_channel_names == [channel_name]
    shape = (2, 4, 8)
    device = fme.get_device()
    input = {
        "global_mean_co2": torch.full(shape, 400e-6, device=device),
        "surface_temperature": 288.0 + torch.rand(shape, device=device),
        "PRESsfc": torch.full(shape, 1.0e5, device=device),
    }
    for k, name in enumerate(config.air_temperature_names(8)):
        input[name] = torch.full(shape, LAYER_TEMPERATURE[k], device=device)
    normalizer = StandardNormalizer(
        means={name: torch.tensor(0.0) for name in names},
        stds={name: torch.tensor(1.0) for name in names},
    )
    seen = {}

    def network_call(input_norm):
        seen.update(input_norm)
        return {"surface_temperature": input_norm["surface_temperature"]}

    step_with_adjustments(
        input=input,
        next_step_input_data={},
        network_calls=network_call,
        normalizer=normalizer,
        corrector=None,
        ocean=None,
        residual_names=None,
        extra_normalized_inputs=derived.extras_normalized,
    )
    # the expected value is computed without the object under test
    columns = dict(
        air_temperature=torch.stack(
            [input[name] for name in config.air_temperature_names(8)], dim=-1
        ),
        surface_temperature=input["surface_temperature"],
        interface_pressure=coordinate.to(str(device)).interface_pressure(
            input["PRESsfc"]
        ),
        co2_volume_mixing_ratio=input["global_mean_co2"],
    )
    if quantity == "forcing":
        value = co2_band_forcing(**columns, reference_co2_volume_mixing_ratio=300e-6)
        assert 0.5 < value.mean() < 3.0
    else:
        value = co2_band_olr(**columns, band_half_width=100.0)
        assert 30.0 < value.mean() < 60.0
    torch.testing.assert_close(seen[channel_name], (value - 50.0) / 10.0)
    assert seen[channel_name].std() > 0  # varies per column
    for name in names:  # the step's own inputs reach the network unchanged
        torch.testing.assert_close(seen[name], input[name])


CHANNEL_NAMES = {"flux": "co2_band_olr", "forcing": "co2_band_forcing"}
IN_NAMES = [
    "global_mean_co2",
    "surface_temperature",
    "PRESsfc",
] + [f"air_temperature_{k}" for k in range(8)]
MEANS = {
    **{name: 250.0 for name in IN_NAMES},
    "global_mean_co2": 400e-6,
    "PRESsfc": 1e5,
}
STDS = {**{name: 10.0 for name in IN_NAMES}, "global_mean_co2": 50e-6, "PRESsfc": 1e3}


def _build_step(
    img_shape: tuple[int, int],
    quantity: Literal["flux", "forcing"] = "flux",
    **step_config_kwargs,
):
    config = SingleModuleStepConfig(
        builder=ModuleSelector(
            type="SphericalFourierNeuralOperatorNet",
            config={"scale_factor": 1, "embed_dim": 4, "num_layers": 2},
        ),
        in_names=IN_NAMES,
        out_names=["surface_temperature", "PRESsfc"],
        normalization=NetworkAndLossNormalizationConfig(
            network=NormalizationConfig(means=MEANS, stds=STDS),
        ),
        co2_band_input=CO2BandInputConfig(mean=50.0, std=10.0, quantity=quantity),
        **step_config_kwargs,
    )
    return config.get_step(
        get_dataset_info(
            img_shape=img_shape,
            vertical_coordinate=HybridSigmaPressureCoordinate(
                ak=torch.tensor(AK), bk=torch.tensor(BK)
            ),
            device=fme.get_device(),
        ),
        lambda _: None,
    )


@pytest.mark.parametrize("quantity", ["flux", "forcing"])
def test_derived_channel_is_masked_when_a_source_input_is_masked(
    quantity: Literal["flux", "forcing"],
):
    img_shape = (8, 16)
    step = _build_step(img_shape, quantity, include_channel_mask_inputs=True)
    device = fme.get_device()
    input = {
        name: MEANS[name] + STDS[name] * torch.rand(2, *img_shape, device=device)
        for name in IN_NAMES
    }
    # sample 0 is missing one layer temperature, as NaN
    input["air_temperature_3"][0] = float("nan")
    data_mask = {"air_temperature_3": torch.tensor([False, True], device=device)}
    seen: list[torch.Tensor] = []
    step.modules[0].register_forward_pre_hook(lambda module, args: seen.append(args[0]))
    input["PRESsfc"].requires_grad_(True)
    output = step.step(
        args=StepArgs(
            input=input, next_step_input_data={}, labels=None, data_mask=data_mask
        ),
    ).output
    output["surface_temperature"].sum().backward()
    # the missing value must not reach the gradients of present inputs
    assert torch.isfinite(input["PRESsfc"].grad).all()
    (network_input,) = seen
    names = step.in_packer.names
    channel = names.index(step.in_packer.names[-1])
    assert names[channel] == CHANNEL_NAMES[quantity]
    derived = network_input[:, channel]
    derived_mask = network_input[:, len(names) + channel]
    assert torch.isfinite(network_input).all()
    assert (derived[0] == 0).all()
    assert (derived_mask[0] == 0).all()
    assert (derived_mask[1] == 1).all()
    # the present sample gets the same value as when nothing is masked
    seen.clear()
    with torch.no_grad():
        step.step(
            args=StepArgs(
                input={name: value[1:].detach() for name, value in input.items()},
                next_step_input_data={},
                labels=None,
            ),
        )
    (unmasked_network_input,) = seen
    assert derived[1].std() > 0
    torch.testing.assert_close(derived[1], unmasked_network_input[0, channel])


@pytest.mark.parametrize("quantity", ["flux", "forcing"])
def test_built_step_appends_the_derived_channel_to_the_network_inputs(
    quantity: Literal["flux", "forcing"],
):
    img_shape = (8, 16)
    step = _build_step(img_shape, quantity)
    assert step.in_packer.names == IN_NAMES + [CHANNEL_NAMES[quantity]]
    assert set(step.input_names) == set(IN_NAMES)
    input = {
        name: MEANS[name]
        + STDS[name] * torch.rand(2, *img_shape, device=fme.get_device())
        for name in IN_NAMES
    }
    output = step.step(
        args=StepArgs(input=input, next_step_input_data={}, labels=None),
    ).output
    for name in ["surface_temperature", "PRESsfc"]:
        assert output[name].shape == (2, *img_shape)
        assert torch.isfinite(output[name]).all()
