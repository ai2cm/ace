"""
Step-derived inputs from a clear-sky model of the CO2 15 micron band: the
outgoing longwave flux in the band, or the CO2 forcing relative to a reference
concentration.

Both use the exponential-band, emission-level model of Jeevanjee et al. (2021,
J. Climate 34(23), "An Analytical Model for Spatially Varying Clear-Sky CO2
Forcing"). The paper uses that model to derive the forcing; the band flux is
obtained here by applying the same model across the band.

The CO2 reference absorption coefficient decays exponentially away from band
center,

    kappa_ref(nu) = kappa_0 * exp(-|nu - nu_0| / l),

and with pressure broadening each wavenumber emits to space from the pressure

    p_em(nu, q) = p_0(q) * exp(|nu - nu_0| / (2 l)),
    p_0(q) = sqrt(2 tau_em g p_ref / (D q kappa_0)),

where q is the CO2 mass concentration. Wavenumbers whose emission pressure
exceeds the surface pressure see the surface. Changing variables from
wavenumber to ln(p_em) (d nu = 2 l d ln p on each side of band center), the
flux over a fixed interval of half-width W about nu_0 is

    F = 4 l * integral_{ln p_0}^{ln p_s} pi B(nu_0, T(p)) d ln p
        + 2 (W - 2 l ln(p_s / p_0)) * pi B(nu_0, T_s).

The forcing of concentration q relative to a reference q_ref is the reduction
in this flux, F(q_ref) - F(q), in which W and the limit p_s cancel:

    forcing = 2 l ln(q / q_ref) * [pi B(nu_0, T_s) - <pi B(nu_0, T)>],

where <.> is the mean over ln p between p_0(q) and p_0(q_ref). This is the
paper's forcing, with its stratospheric temperature taken as that mean; when
both emission pressures lie in one model layer it is that layer's temperature.
The surface pressure then enters only through the pressures of any layer
interfaces between the two emission pressures.

Water vapor is not represented. Temperature is taken as constant within each
model layer, so both quantities are continuous in every input and no level is
selected.
"""

import dataclasses
import math
from typing import Literal

import torch

from fme.core.coordinates import HybridSigmaPressureCoordinate, VerticalCoordinate
from fme.core.typing_ import TensorMapping

# Jeevanjee et al. (2021), section 2 and Table 1.
BAND_CENTER_WAVENUMBER = 667.5  # nu_0, cm^-1
SPECTROSCOPIC_DECAY = 10.2  # l, cm^-1
REFERENCE_ABSORPTION = 50.0  # kappa_0, m^2 kg^-1, at (250 K, 100 hPa)
REFERENCE_PRESSURE = 1.0e4  # p_ref, Pa
DIFFUSIVITY_FACTOR = 1.5  # D
EMISSION_OPTICAL_DEPTH = 0.5  # tau_em
GRAVITY = 9.80665  # m s^-2
CO2_MOLAR_MASS_RATIO = 44.01 / 28.97  # CO2 / dry air

_PLANCK_C1 = 1.191042972e-16  # 2 h c^2, W m^2 sr^-1
_PLANCK_C2 = 1.438776877e-2  # h c / k, m K


def planck_flux_density(temperature: torch.Tensor) -> torch.Tensor:
    """
    Hemispheric Planck flux density pi * B(nu_0, T) at the CO2 band center.

    Args:
        temperature: Temperature in K.

    Returns:
        Flux density in W m^-2 (cm^-1)^-1.
    """
    wavenumber = BAND_CENTER_WAVENUMBER * 100.0  # m^-1
    radiance = (
        _PLANCK_C1 * wavenumber**3 / torch.expm1(_PLANCK_C2 * wavenumber / temperature)
    )  # W m^-2 sr^-1 (m^-1)^-1
    return math.pi * 100.0 * radiance


def band_center_emission_pressure(
    co2_volume_mixing_ratio: torch.Tensor,
) -> torch.Tensor:
    """
    Emission pressure p_0 at the CO2 band center, in Pa.

    Args:
        co2_volume_mixing_ratio: CO2 volume mixing ratio (mol/mol).
    """
    q = co2_volume_mixing_ratio * CO2_MOLAR_MASS_RATIO
    return torch.sqrt(
        2.0
        * EMISSION_OPTICAL_DEPTH
        * GRAVITY
        * REFERENCE_PRESSURE
        / (DIFFUSIVITY_FACTOR * q * REFERENCE_ABSORPTION)
    )


def co2_band_olr(
    air_temperature: torch.Tensor,
    surface_temperature: torch.Tensor,
    interface_pressure: torch.Tensor,
    co2_volume_mixing_ratio: torch.Tensor,
    band_half_width: float,
) -> torch.Tensor:
    """
    Clear-sky outgoing longwave flux in the CO2 band, per column.

    Args:
        air_temperature: Layer temperatures in K, shape [..., n_layers],
            ordered top to bottom.
        surface_temperature: Surface temperature in K, shape [...].
        interface_pressure: Layer interface pressures in Pa, shape
            [..., n_layers + 1], ordered top to bottom.
        co2_volume_mixing_ratio: CO2 volume mixing ratio (mol/mol), shape [...].
        band_half_width: Half-width W of the spectral interval about band
            center, in cm^-1.

    Returns:
        Flux in W m^-2, shape [...].
    """
    p0 = band_center_emission_pressure(co2_volume_mixing_ratio)
    log_p0 = torch.log(p0)
    log_p_surface = torch.log(interface_pressure[..., -1])
    emitting_thickness = _emitting_thickness(interface_pressure, p0)
    atmosphere = (
        4.0
        * SPECTROSCOPIC_DECAY
        * (planck_flux_density(air_temperature) * emitting_thickness).sum(dim=-1)
    )
    absorbing_half_width = 2.0 * SPECTROSCOPIC_DECAY * (log_p_surface - log_p0)
    surface = (
        2.0
        * (band_half_width - absorbing_half_width)
        * planck_flux_density(surface_temperature)
    )
    return atmosphere + surface


def co2_band_forcing(
    air_temperature: torch.Tensor,
    surface_temperature: torch.Tensor,
    interface_pressure: torch.Tensor,
    co2_volume_mixing_ratio: torch.Tensor,
    reference_co2_volume_mixing_ratio: float,
) -> torch.Tensor:
    """
    Clear-sky CO2 forcing relative to a reference concentration, per column.

    This is the reduction in the CO2-band outgoing longwave flux,
    ``co2_band_olr`` at the reference concentration minus its value at the
    given concentration, for any band half-width wide enough to contain the
    absorbing part of the band.

    Args:
        air_temperature: Layer temperatures in K, shape [..., n_layers],
            ordered top to bottom.
        surface_temperature: Surface temperature in K, shape [...].
        interface_pressure: Layer interface pressures in Pa, shape
            [..., n_layers + 1], ordered top to bottom.
        co2_volume_mixing_ratio: CO2 volume mixing ratio (mol/mol), shape [...].
        reference_co2_volume_mixing_ratio: Reference CO2 volume mixing ratio
            (mol/mol), at which the forcing is zero.

    Returns:
        Forcing in W m^-2, shape [...], positive when CO2 exceeds the
        reference.
    """
    p0 = band_center_emission_pressure(co2_volume_mixing_ratio)
    p0_reference = band_center_emission_pressure(
        torch.full_like(co2_volume_mixing_ratio, reference_co2_volume_mixing_ratio)
    )
    # The difference of thicknesses is taken before weighting by the Planck
    # function, so the forcing is not a small difference of two large fluxes.
    lost_thickness = _emitting_thickness(
        interface_pressure, p0_reference
    ) - _emitting_thickness(interface_pressure, p0)
    atmosphere = (
        4.0
        * SPECTROSCOPIC_DECAY
        * (planck_flux_density(air_temperature) * lost_thickness).sum(dim=-1)
    )
    # ln(q / q_ref) = 2 ln(p_0(q_ref) / p_0(q))
    surface = (
        4.0
        * SPECTROSCOPIC_DECAY
        * (torch.log(p0_reference) - torch.log(p0))
        * planck_flux_density(surface_temperature)
    )
    return atmosphere + surface


def _emitting_thickness(
    interface_pressure: torch.Tensor, emission_pressure: torch.Tensor
) -> torch.Tensor:
    """
    Thickness in ln(p) of the part of each layer below an emission pressure.

    Args:
        interface_pressure: Layer interface pressures in Pa, shape
            [..., n_layers + 1], ordered top to bottom.
        emission_pressure: Pressure in Pa above which nothing emits to space,
            shape [...].

    Returns:
        Thicknesses of shape [..., n_layers].
    """
    # Interfaces are limited to the emission pressure before the log because
    # the model-top interface may be at zero pressure, where the log and its
    # gradient are not finite.
    log_p = torch.log(
        torch.maximum(interface_pressure, emission_pressure.unsqueeze(-1))
    )
    return log_p[..., 1:] - log_p[..., :-1]


@dataclasses.dataclass
class CO2BandInputConfig:
    """
    Give the network a Step-derived clear-sky estimate from the CO2 band as
    an additional input channel: the outgoing longwave flux in the band, or
    the CO2 forcing relative to a reference concentration.

    The quantity is computed each step from the step's input temperatures,
    surface pressure and CO2, so in a rollout it follows the predicted
    temperatures. It is normalized with ``mean`` and ``std`` and appended to
    the network's input channels under ``channel_name``; the step's
    ``in_names`` and data requirements are unchanged.

    The band flux depends on every layer temperature. The forcing depends on
    the surface temperature and on the layers between the band-center emission
    pressures of the input and reference CO2 (the top layer alone, when both
    lie within it), and is zero wherever CO2 equals the reference.

    The channel is absent for a sample when any input it is computed from is
    absent in the data. Input dropout treats it as a channel of its own:
    dropping a source input does not drop it.

    Parameters:
        mean: Mean of the quantity over training data, in W m^-2, used to
            normalize the channel.
        std: Standard deviation of the quantity over training data, in
            W m^-2, used to normalize the channel.
        quantity: "flux" for the outgoing longwave flux in the band, or
            "forcing" for the reduction in that flux relative to its value
            at ``reference_co2``.
        reference_co2: CO2 volume mixing ratio (mol/mol) at which the forcing
            is zero. Only used when ``quantity`` is "forcing".
        co2_name: Name of the CO2 volume mixing ratio (mol/mol) input.
        surface_temperature_name: Name of the surface temperature input.
        surface_pressure_name: Name of the surface pressure input.
        air_temperature_prefix: Prefix of the layer temperature inputs, which
            are named ``<prefix><k>`` for layer k, ordered top to bottom.
        band_half_width: Half-width of the spectral interval about the band
            center, in cm^-1. Only used when ``quantity`` is "flux", as the
            forcing does not depend on it. Must exceed the half-width over
            which CO2 is opaque, about 80 cm^-1 at 280 ppmv and 94 cm^-1 at
            1120 ppmv for a 1000 hPa surface.
        channel_name: Name of the additional input channel, which must not be
            one of the step's ``in_names``. Defaults to "co2_band_olr" for
            the flux and "co2_band_forcing" for the forcing.
    """

    mean: float
    std: float
    quantity: Literal["flux", "forcing"] = "flux"
    reference_co2: float = 280e-6
    co2_name: str = "global_mean_co2"
    surface_temperature_name: str = "surface_temperature"
    surface_pressure_name: str = "PRESsfc"
    air_temperature_prefix: str = "air_temperature_"
    band_half_width: float = 100.0
    channel_name: str | None = None

    def __post_init__(self):
        if self.quantity not in ("flux", "forcing"):
            raise ValueError(
                f"quantity must be 'flux' or 'forcing', got '{self.quantity}'"
            )
        if self.std <= 0:
            raise ValueError(f"std must be positive, got {self.std}")
        if self.reference_co2 <= 0:
            raise ValueError(
                f"reference_co2 must be positive, got {self.reference_co2}"
            )
        if self.band_half_width <= 0:
            raise ValueError(
                f"band_half_width must be positive, got {self.band_half_width}"
            )

    @property
    def input_channel_name(self) -> str:
        """Name of the additional input channel given to the network."""
        if self.channel_name is not None:
            return self.channel_name
        return "co2_band_forcing" if self.quantity == "forcing" else "co2_band_olr"

    def air_temperature_names(self, n_layers: int) -> list[str]:
        return [f"{self.air_temperature_prefix}{k}" for k in range(n_layers)]

    def validate_names(self, in_names: list[str]) -> None:
        """
        Check the config against the step's input names.

        Layer temperature names depend on the vertical coordinate, so they
        are checked in ``build``.
        """
        if self.input_channel_name in in_names:
            raise ValueError(
                f"co2_band_input channel_name '{self.input_channel_name}' must "
                "not be in in_names"
            )
        for name in (
            self.co2_name,
            self.surface_temperature_name,
            self.surface_pressure_name,
        ):
            if name not in in_names:
                raise ValueError(f"co2_band_input requires '{name}' to be in in_names")

    def build(
        self, vertical_coordinate: VerticalCoordinate, in_names: list[str]
    ) -> "CO2BandInput":
        # VerticalCoordinate is a union over coordinate types; only the hybrid
        # sigma-pressure one defines the interface pressures the flux needs.
        if not isinstance(vertical_coordinate, HybridSigmaPressureCoordinate):
            raise ValueError(
                "co2_band_input requires a hybrid sigma-pressure vertical "
                f"coordinate, got {type(vertical_coordinate).__name__}"
            )
        n_layers = len(vertical_coordinate) - 1
        for name in self.air_temperature_names(n_layers):
            if name not in in_names:
                raise ValueError(f"co2_band_input requires '{name}' to be in in_names")
        return CO2BandInput(self, vertical_coordinate)


class CO2BandInput:
    """Computes the normalized CO2-band quantity given to the network."""

    def __init__(
        self,
        config: CO2BandInputConfig,
        vertical_coordinate: HybridSigmaPressureCoordinate,
    ):
        self._config = config
        self._vertical_coordinate = vertical_coordinate
        self._air_temperature_names = config.air_temperature_names(
            len(vertical_coordinate) - 1
        )
        self._source_names = [
            config.co2_name,
            config.surface_temperature_name,
            config.surface_pressure_name,
            *self._air_temperature_names,
        ]

    @property
    def extra_channel_names(self) -> list[str]:
        """Names of the input channels added beyond the step's in_names."""
        return [self._config.input_channel_name]

    def channel_mask(self, data_mask: TensorMapping) -> dict[str, torch.Tensor]:
        """
        Presence mask of the derived channel, keyed by its channel name.

        It is present for a sample only where every input it is
        computed from is present.

        Args:
            data_mask: Per-variable boolean masks of shape [batch], where
                False marks a sample's variable as absent.

        Returns:
            The channel's mask, or an empty dict if none of its source
            variables is in ``data_mask``.
        """
        source_masks = [
            data_mask[name] for name in self._source_names if name in data_mask
        ]
        if len(source_masks) == 0:
            return {}
        return {self._config.input_channel_name: torch.stack(source_masks).all(dim=0)}

    def value(self, input: TensorMapping) -> torch.Tensor:
        """The configured quantity in W m^-2 from denormalized step inputs."""
        surface_pressure = input[self._config.surface_pressure_name]
        coordinate = self._vertical_coordinate.to(str(surface_pressure.device))
        air_temperature = torch.stack(
            [input[name] for name in self._air_temperature_names], dim=-1
        )
        surface_temperature = input[self._config.surface_temperature_name]
        interface_pressure = coordinate.interface_pressure(surface_pressure)
        co2 = input[self._config.co2_name]
        if self._config.quantity == "forcing":
            return co2_band_forcing(
                air_temperature=air_temperature,
                surface_temperature=surface_temperature,
                interface_pressure=interface_pressure,
                co2_volume_mixing_ratio=co2,
                reference_co2_volume_mixing_ratio=self._config.reference_co2,
            )
        return co2_band_olr(
            air_temperature=air_temperature,
            surface_temperature=surface_temperature,
            interface_pressure=interface_pressure,
            co2_volume_mixing_ratio=co2,
            band_half_width=self._config.band_half_width,
        )

    def extras_normalized(
        self, input: TensorMapping, data_mask: TensorMapping | None = None
    ) -> dict[str, torch.Tensor]:
        """
        The normalized quantity, keyed by its input channel name.

        Samples where a source variable is absent get a normalized value of
        zero. The quantity is not evaluated for them, so missing values (which
        may be NaN) affect neither the result nor its gradients.

        Args:
            input: Denormalized step inputs, with batch as the first dimension.
            data_mask: Per-variable boolean masks of shape [batch], where
                False marks a sample's variable as absent.
        """
        name = self._config.input_channel_name
        present = self.channel_mask(data_mask) if data_mask is not None else {}
        if name not in present:
            value = self.value(input)
            return {name: (value - self._config.mean) / self._config.std}
        mask = present[name]
        sources = {source: input[source][mask] for source in self._source_names}
        value = self.value(sources)
        reference = input[self._config.surface_pressure_name]
        normalized = torch.zeros(
            reference.shape, dtype=value.dtype, device=value.device
        )
        normalized[mask] = (value - self._config.mean) / self._config.std
        return {name: normalized}
