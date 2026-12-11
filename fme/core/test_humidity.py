import torch

from fme.core.constants import RDGAS, RVGAS
from fme.core.coordinates import HybridSigmaPressureCoordinate
from fme.core.humidity import (
    bolton_saturation_vapor_pressure,
    layer_mean_pressure,
    relative_humidity_from_specific_total_water,
    saturation_specific_humidity,
    specific_total_water_from_relative_humidity,
)


def test_bolton_at_freezing_point():
    # Bolton (1980) yields exactly 6.112 hPa at T_C = 0.
    result = bolton_saturation_vapor_pressure(torch.tensor(273.15))
    torch.testing.assert_close(result, torch.tensor(6.112))


def test_bolton_monotonic_in_temperature():
    temps = torch.linspace(250.0, 320.0, 10)
    es = bolton_saturation_vapor_pressure(temps)
    diffs = es[1:] - es[:-1]
    assert (diffs > 0).all()


def test_bolton_reference_value_at_300k():
    # Bolton (1980): T_C = 26.85; e_s ≈ 6.112 * exp(17.67 * 26.85 / 270.35)
    # ≈ 35.30 hPa
    result = bolton_saturation_vapor_pressure(torch.tensor(300.0))
    torch.testing.assert_close(result, torch.tensor(35.345211), rtol=1e-5, atol=1e-4)


def test_bolton_preserves_shape():
    t = torch.full((2, 3, 4), 285.0)
    es = bolton_saturation_vapor_pressure(t)
    assert es.shape == t.shape


def test_saturation_specific_humidity_worked_example():
    # At T = 300 K, e_s ≈ 35.345 hPa = 3534.5 Pa. At p = 1000 hPa = 1e5 Pa,
    # q_sat = eps * e_s / (p - (1 - eps) * e_s).
    t = torch.tensor(300.0)
    p = torch.tensor(1.0e5)
    eps = RDGAS / RVGAS
    e_s = bolton_saturation_vapor_pressure(t) * 100.0
    expected = eps * e_s / (p - (1.0 - eps) * e_s)
    result = saturation_specific_humidity(t, p)
    torch.testing.assert_close(result, expected)
    # sanity: a warm near-surface value is a small positive mixing ratio
    assert 0.01 < result.item() < 0.04


def test_saturation_specific_humidity_increases_with_temperature():
    p = torch.full((5,), 1.0e5)
    t = torch.linspace(250.0, 305.0, 5)
    qsat = saturation_specific_humidity(t, p)
    assert (qsat[1:] - qsat[:-1] > 0).all()


def test_saturation_specific_humidity_decreases_with_pressure():
    t = torch.full((5,), 290.0)
    p = torch.linspace(3.0e4, 1.0e5, 5)
    qsat = saturation_specific_humidity(t, p)
    # at fixed temperature, higher pressure means lower saturation mixing ratio
    assert (qsat[1:] - qsat[:-1] < 0).all()


def test_saturation_specific_humidity_broadcasts():
    t = torch.full((2, 3, 4), 285.0)
    p = torch.full((2, 3, 4), 9.0e4)
    qsat = saturation_specific_humidity(t, p)
    assert qsat.shape == (2, 3, 4)


def test_layer_mean_pressure_is_mean_of_bounding_interfaces():
    coordinate = HybridSigmaPressureCoordinate(
        ak=torch.tensor([0.0, 1000.0, 0.0]), bk=torch.tensor([0.0, 0.5, 1.0])
    )
    surface_pressure = torch.tensor([1e5, 9e4])
    result = layer_mean_pressure(coordinate, surface_pressure)
    interface = coordinate.interface_pressure(surface_pressure)
    expected = 0.5 * (interface[..., :-1] + interface[..., 1:])
    assert result.shape == (2, 2)
    torch.testing.assert_close(result, expected)


def test_relative_humidity_and_specific_total_water_round_trip():
    temperature = torch.linspace(230.0, 310.0, 9)
    pressure = torch.linspace(2e4, 1e5, 9)
    relative_humidity = torch.linspace(-0.1, 1.3, 9)  # no clipping either way
    q = specific_total_water_from_relative_humidity(
        relative_humidity, temperature, pressure
    )
    torch.testing.assert_close(
        q, relative_humidity * saturation_specific_humidity(temperature, pressure)
    )
    torch.testing.assert_close(
        relative_humidity_from_specific_total_water(q, temperature, pressure),
        relative_humidity,
    )
