from typing import Protocol

import torch

from fme.core.constants import FREEZING_TEMPERATURE_KELVIN, RDGAS, RVGAS

# Ratio of the gas constant of dry air to that of water vapor (~0.622).
EPSILON_WATER_VAPOR = RDGAS / RVGAS


def bolton_saturation_vapor_pressure(temperature_kelvin: torch.Tensor) -> torch.Tensor:
    """Saturation vapor pressure over liquid water from the Bolton (1980) formula.

    Returns ``e_s = 6.112 * exp(17.67 * T_C / (T_C + 243.5))`` in hPa, where
    ``T_C`` is temperature in degrees Celsius.

    Args:
        temperature_kelvin: Temperature in Kelvin.

    Returns:
        Saturation vapor pressure in hPa, same shape as input.
    """
    t_c = temperature_kelvin - FREEZING_TEMPERATURE_KELVIN
    return 6.112 * torch.exp(17.67 * t_c / (t_c + 243.5))


def saturation_specific_humidity(
    temperature_kelvin: torch.Tensor,
    pressure_pa: torch.Tensor,
) -> torch.Tensor:
    """Saturation specific humidity over liquid water in kg/kg.

    Derived from the Bolton (1980) saturation vapor pressure ``e_s`` and the
    ambient pressure ``p`` as

        q_sat = eps * e_s / (p - (1 - eps) * e_s),

    where ``eps = R_dry / R_vapor``.  ``e_s`` is converted from hPa (the unit
    returned by :func:`bolton_saturation_vapor_pressure`) to Pa so it matches
    ``pressure_pa``.

    Args:
        temperature_kelvin: Temperature in Kelvin.
        pressure_pa: Ambient pressure in Pa, broadcastable to the temperature.

    Returns:
        Saturation specific humidity in kg/kg, broadcast to the common shape.
    """
    e_s_pa = bolton_saturation_vapor_pressure(temperature_kelvin) * 100.0
    return (
        EPSILON_WATER_VAPOR
        * e_s_pa
        / (pressure_pa - (1.0 - EPSILON_WATER_VAPOR) * e_s_pa)
    )


class HasInterfacePressure(Protocol):
    def interface_pressure(self, surface_pressure: torch.Tensor) -> torch.Tensor:
        """Pressure at layer interfaces, with a trailing vertical dimension."""
        ...


def layer_mean_pressure(
    vertical_coordinate: HasInterfacePressure,
    surface_pressure: torch.Tensor,
) -> torch.Tensor:
    """Layer-mean pressure in Pa: the mean of the interface pressures bounding
    each layer.

    Args:
        vertical_coordinate: Vertical coordinate giving interface pressures.
        surface_pressure: Surface pressure in Pa.

    Returns:
        Layer-mean pressure with a trailing layer dimension of length
        ``n_interfaces - 1``.
    """
    interface_pressure = vertical_coordinate.interface_pressure(surface_pressure)
    return 0.5 * (interface_pressure[..., :-1] + interface_pressure[..., 1:])


def specific_total_water_from_relative_humidity(
    relative_humidity: torch.Tensor,
    temperature_kelvin: torch.Tensor,
    pressure_pa: torch.Tensor,
) -> torch.Tensor:
    """Specific total water ``relative_humidity * q_sat(T, p)`` in kg/kg, with
    ``q_sat`` from :func:`saturation_specific_humidity`. No clipping is
    applied. Returned in the dtype of ``relative_humidity``.
    """
    q_sat = saturation_specific_humidity(temperature_kelvin, pressure_pa)
    return (relative_humidity * q_sat).to(relative_humidity.dtype)


def relative_humidity_from_specific_total_water(
    specific_total_water: torch.Tensor,
    temperature_kelvin: torch.Tensor,
    pressure_pa: torch.Tensor,
) -> torch.Tensor:
    """Relative humidity ``specific_total_water / q_sat(T, p)``, the inverse of
    :func:`specific_total_water_from_relative_humidity`. No clipping is
    applied: total water includes condensate, so values above 1 are expected.
    Returned in the dtype of ``specific_total_water``.
    """
    q_sat = saturation_specific_humidity(temperature_kelvin, pressure_pa)
    return (specific_total_water / q_sat).to(specific_total_water.dtype)
