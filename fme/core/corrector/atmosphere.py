import dataclasses
import datetime
from collections.abc import Callable, Mapping
from typing import Any, Literal, Protocol

import torch

import fme
from fme.core.atmosphere_data import (
    AtmosphereData,
    HasAtmosphereVerticalIntegral,
    compute_layer_thickness,
)
from fme.core.constants import GRAVITY, SPECIFIC_HEAT_OF_DRY_AIR_CONST_VOLUME
from fme.core.corrector.registry import (
    Correction,
    CorrectionSequence,
    CorrectorConfigABC,
)
from fme.core.corrector.state import CorrectorState
from fme.core.corrector.utils import ForcePositive
from fme.core.dataset_info import DatasetInfo
from fme.core.gridded_ops import GriddedOperations
from fme.core.registry.corrector import CorrectorSelector
from fme.core.typing_ import TensorDict, TensorMapping


class AreaWeightedMean(Protocol):
    def __call__(
        self, data: torch.Tensor, keepdim: bool = False, name: str | None = None
    ) -> torch.Tensor: ...


@dataclasses.dataclass
class EnergyBudgetConfig:
    """Configuration for total energy budget correction.

    Parameters:
        method: Method to use for total energy budget correction. The available option
            is "constant_temperature", which enforces conservation of total energy by
            imposing a vertically and horizontally uniform air temperature correction.
        constant_unaccounted_heating: Column-integrated heating in W/m**2 to be added
            to the energy flux into the atmosphere when conserving total energy.
            This can be useful for correcting errors in energy budget in target data.
            The same additional heating is imposed at all time steps and grid cells.
    """

    method: Literal["constant_temperature"]
    constant_unaccounted_heating: float = 0.0


@dataclasses.dataclass
class ConserveDryAir:
    """Correction that pins the global-mean dry-air mass to its IC value.

    Bundles the operators needed to apply the dry-air conservation step. The
    reference dry-air mass is seeded from ``input_data`` the first time it runs
    and carried across steps via ``corrector_state``.
    """

    area_weighted_mean: AreaWeightedMean
    vertical_coordinate: HasAtmosphereVerticalIntegral | None
    precision: torch.dtype

    def __call__(
        self,
        input_data: TensorMapping,
        gen_data: TensorMapping,
        forcing_data: TensorMapping,
        corrector_state: CorrectorState | None,
    ) -> tuple[TensorDict, CorrectorState | None]:
        """
        Returns:
            A tuple whose ``TensorDict`` contains only the fields modified by
            this correction (the surface pressure adjusted to conserve dry air).
        """
        if self.vertical_coordinate is None:
            raise ValueError(
                "conserve_dry_air is set to True, but no vertical coordinate is "
                "available."
            )
        corrector_state = _seed_global_dry_air_mass(
            input_data=input_data,
            corrector_state=corrector_state,
            area_weighted_mean=self.area_weighted_mean,
            vertical_coordinate=self.vertical_coordinate,
            precision=self.precision,
        )
        assert corrector_state.global_dry_air_mass is not None
        corrected = _adjust_gen_dry_air_to_target(
            gen_data,
            target_global_dry_air=corrector_state.global_dry_air_mass,
            area_weighted_mean=self.area_weighted_mean,
            vertical_coordinate=self.vertical_coordinate,
            precision=self.precision,
        )
        return corrected, corrector_state


@dataclasses.dataclass
class ZeroGlobalMeanMoistureAdvection:
    """Correction that forces zero global-mean moisture advection."""

    area_weighted_mean: AreaWeightedMean

    def __call__(
        self,
        input_data: TensorMapping,
        gen_data: TensorMapping,
        forcing_data: TensorMapping,
        corrector_state: CorrectorState | None,
    ) -> tuple[TensorDict, CorrectorState | None]:
        """
        Returns:
            A tuple whose ``TensorDict`` contains only the field modified by this
            correction (the moisture advection tendency).
        """
        corrected = _force_zero_global_mean_moisture_advection(
            gen_data=gen_data,
            area_weighted_mean=self.area_weighted_mean,
        )
        return corrected, corrector_state


@dataclasses.dataclass
class MoistureBudgetCorrection:
    """Correction that closes the moisture budget via the configured terms.

    When ``clip_frozen_precipitation`` is True, after closing the moisture budget
    the frozen precipitation rate (``total_frozen_precipitation_rate``) is clipped
    to the -- possibly corrected -- total precipitation rate when frozen
    precipitation is predicted, since frozen precipitation is a component of total
    precipitation and cannot exceed it.
    """

    area_weighted_mean: AreaWeightedMean
    vertical_coordinate: HasAtmosphereVerticalIntegral | None
    timestep_seconds: float
    terms_to_modify: Literal[
        "precipitation",
        "evaporation",
        "advection_and_precipitation",
        "advection_and_evaporation",
    ]
    clip_frozen_precipitation: bool = False

    def __call__(
        self,
        input_data: TensorMapping,
        gen_data: TensorMapping,
        forcing_data: TensorMapping,
        corrector_state: CorrectorState | None,
    ) -> tuple[TensorDict, CorrectorState | None]:
        """
        Returns:
            A tuple whose ``TensorDict`` contains only the fields modified by
            this correction.
        """
        if self.vertical_coordinate is None:
            raise ValueError(
                "Moisture budget correction is turned on, but no vertical "
                "coordinate is available."
            )
        corrected = _force_conserve_moisture(
            input_data=input_data,
            gen_data=gen_data,
            area_weighted_mean=self.area_weighted_mean,
            vertical_coordinate=self.vertical_coordinate,
            timestep_seconds=self.timestep_seconds,
            terms_to_modify=self.terms_to_modify,
        )
        if self.clip_frozen_precipitation:
            # Clip frozen precipitation against the (possibly corrected) total
            # precipitation rate. Done here, after the budget correction, so the
            # ceiling is the final precipitation rate.
            frozen_clip = _clip_frozen_precipitation({**gen_data, **corrected})
            corrected = {**corrected, **frozen_clip}
        return corrected, corrector_state


@dataclasses.dataclass
class SnowGainCap:
    """Correction that caps the gain of a snow amount at frozen precipitation."""

    snow_amount_name: str
    timestep_seconds: float

    def __call__(
        self,
        input_data: TensorMapping,
        gen_data: TensorMapping,
        forcing_data: TensorMapping,
        corrector_state: CorrectorState | None,
    ) -> tuple[TensorDict, CorrectorState | None]:
        """
        Returns:
            A tuple whose ``TensorDict`` contains only the capped snow amount.
        """
        corrected = _cap_snow_gain(
            input_data=input_data,
            gen_data=gen_data,
            snow_amount_name=self.snow_amount_name,
            timestep_seconds=self.timestep_seconds,
        )
        return corrected, corrector_state


@dataclasses.dataclass
class TotalEnergyBudgetCorrection:
    """Correction that conserves an idealized total energy budget."""

    area_weighted_mean: AreaWeightedMean
    vertical_coordinate: HasAtmosphereVerticalIntegral | None
    timestep_seconds: float
    method: Literal["constant_temperature"]
    unaccounted_heating: float

    def __call__(
        self,
        input_data: TensorMapping,
        gen_data: TensorMapping,
        forcing_data: TensorMapping,
        corrector_state: CorrectorState | None,
    ) -> tuple[TensorDict, CorrectorState | None]:
        """
        Returns:
            A tuple whose ``TensorDict`` contains only the fields modified by
            this correction (the air temperature at every vertical level).
        """
        if self.vertical_coordinate is None:
            raise ValueError(
                "Energy budget correction is turned on, but no vertical coordinate"
                " is available."
            )
        corrected = _force_conserve_total_energy(
            input_data=input_data,
            gen_data=gen_data,
            forcing_data=forcing_data,
            area_weighted_mean=self.area_weighted_mean,
            vertical_coordinate=self.vertical_coordinate,
            timestep_seconds=self.timestep_seconds,
            method=self.method,
            unaccounted_heating=self.unaccounted_heating,
        )
        return corrected, corrector_state


@CorrectorSelector.register("atmosphere_corrector")
@dataclasses.dataclass
class AtmosphereCorrectorConfig(CorrectorConfigABC):
    r"""
    Configuration for the post-step state corrector.

    ``conserve_dry_air`` enforces the constraint that:

    .. math::

        global\_dry\_air = global\_mean(ps -
        sum_k((ak\_diff + bk\_diff \* ps) \* wat_k))

    in the generated data is equal to its value at the initial condition. The
    reference is captured the first time the corrector runs (using the
    ``input_data`` it sees, which is the IC during the first step of inference
    or training rollout) and threaded across step calls via ``CorrectorState``.
    The correction is applied by adding a globally-constant offset to the
    surface pressure in each column. As per-mass values such as mixing ratios
    of water are unchanged, this can cause changes in total water or energy.
    Note all global means here are area-weighted.

    ``zero_global_mean_moisture_advection`` enforces the constraint that:

    .. math::

        global\_mean(tendency\_of\_total\_water\_path\_due\_to\_advection) = 0

    in the generated data. This is done by adding a globally-constant correction
    to the moisture advection tendency in each column.

    ``moisture_budget_correction`` enforces closure of the moisture budget equation:

    .. math::

        tendency\_of\_total\_water\_path = (evaporation\_rate - precipitation\_rate
        \\\\ + tendency\_of\_total\_water\_path\_due\_to\_advection)

    in the generated data, where ``tendency_of_total_water_path`` is the difference
    between the total water path at the current timestep and the previous
    timestep divided by the time difference. This is done by modifying the
    precipitation, evaporation, and/or moisture advection tendency fields as
    described in the ``moisture_budget_correction`` attribute. When
    advection tendency is modified, this budget equation is enforced in each
    column, while when only precipitation or evaporation are modified, only
    the global mean of the budget equation is enforced.

    When enforcing moisture budget closure, we assume the global mean moisture
    advection is zero. Therefore ``zero_global_mean_moisture_advection`` must be
    True if using a ``moisture_budget_correction`` option other than ``None``.

    Parameters:
        conserve_dry_air: If True, pin the global-mean dry-air mass of the
            generated data to its value at the initial condition. The reference
            is captured the first time the corrector runs (from ``input_data``,
            which is the IC during the first step of an inference or training
            rollout) and threaded across step calls via ``CorrectorState``.
            The correction is applied by adding a globally-constant offset to
            the dry-air pressure of each column and solving for the consistent
            surface pressure. As per-mass values such as mixing ratios of water
            are unchanged, this can cause changes in total water or energy.
        zero_global_mean_moisture_advection: If True, force the generated data to
            have zero global mean moisture advection by subtracting a constant
            offset from the moisture advection tendency of each column.
        moisture_budget_correction: If not "None", force the generated data to
            conserve global or column-local moisture by modifying budget fields.
            Options are:

            - ``precipitation``: multiply precipitation by a scale factor
              to close the global moisture budget.
            - ``evaporation``: multiply evaporation by a scale factor
              to close the global moisture budget.
            - ``advection_and_precipitation``: after applying the "precipitation"
              global-mean correction above, recompute the column-integrated
              advective tendency as the budget residual,
              ensuring column budget closure.
            - ``advection_and_evaporation``: after applying the "evaporation"
              global-mean correction above, recompute the column-integrated
              advective tendency as the budget residual,
              ensuring column budget closure.

        force_positive_names: Names of fields that should be forced to be greater
            than or equal to zero. This is useful for fields like precipitation.
        total_energy_budget_correction: If not None, force the generated data to
            conserve an idealized version of total energy using the provided
            configuration.
        keep_gradient_through_clamps: If True, apply the ``force_positive_names``
            clamp with a straight-through estimator: the forward value is still
            clamped to be non-negative, but gradient flows as if the clamp had
            not happened, so clamped-negative cells still get a learning signal.
        clip_frozen_precipitation: If True, and ``moisture_budget_correction`` is
            enabled and the frozen precipitation rate
            (``total_frozen_precipitation_rate``) is predicted, clip it to be less
            than or equal to the -- possibly corrected -- total precipitation rate
            (``PRATEsfc``) in each grid cell, since frozen precipitation is a
            component of total precipitation. The clip runs as part of the
            moisture budget correction, before any ``total_energy_budget_correction``,
            since frozen precipitation contributes to the surface energy flux via
            the latent heat of freezing. Defaults to False so that previously
            trained checkpoints, which did not apply this clip, are unaffected.
        snow_gain_cap_name: If set, the name of a snow amount field (snow water
            equivalent, kg/m**2) whose gain over a step is capped at the frozen
            precipitation (``total_frozen_precipitation_rate``, kg/m**2/s) that
            falls during the step: the generated snow amount is at most the
            input snow amount plus the frozen precipitation rate times the
            timestep. Snow loss is not constrained. Cells where the input snow
            amount is NaN (outside a masked field's domain) are left unchanged.
            Runs after the moisture budget correction, so the cap uses the
            corrected, and if ``clip_frozen_precipitation`` is set clipped,
            frozen precipitation rate. Requires the frozen precipitation rate to
            be predicted. The cap compares the two fields cell by cell, so they
            should share a per-area convention; precipitation per unit cell area
            against snow per unit land area is a close approximation where the
            precipitation rate is uniform within a cell.
    """

    @classmethod
    def remove_deprecated_keys(cls, state: Mapping[str, Any]) -> dict[str, Any]:
        return dict(state)

    conserve_dry_air: bool = False
    zero_global_mean_moisture_advection: bool = False
    moisture_budget_correction: (
        Literal[
            "precipitation",
            "evaporation",
            "advection_and_precipitation",
            "advection_and_evaporation",
        ]
        | None
    ) = None
    force_positive_names: list[str] = dataclasses.field(default_factory=list)
    total_energy_budget_correction: EnergyBudgetConfig | None = None
    keep_gradient_through_clamps: bool = False
    clip_frozen_precipitation: bool = False
    snow_gain_cap_name: str | None = None

    def _get_corrector(
        self,
        dataset_info: DatasetInfo,
    ) -> "AtmosphereCorrector":
        return self._build(
            dataset_info.gridded_operations,
            dataset_info.atmosphere_vertical_coordinate,
            dataset_info.timestep,
        )

    def _build(
        self,
        gridded_operations: GriddedOperations,
        vertical_coordinate: HasAtmosphereVerticalIntegral | None,
        timestep: datetime.timedelta,
    ) -> "AtmosphereCorrector":
        area_weighted_mean = gridded_operations.area_weighted_mean
        timestep_seconds = timestep.total_seconds()
        corrections: list[Correction] = []
        if len(self.force_positive_names) > 0:
            # do this step before imposing other conservation correctors, since
            # otherwise it could end up creating violations of those constraints.
            corrections.append(
                ForcePositive(
                    self.force_positive_names,
                    keep_gradient=self.keep_gradient_through_clamps,
                )
            )
        if self.conserve_dry_air:
            if fme.get_device() == torch.device("mps", 0):
                precision = torch.float32
            else:
                precision = torch.float64
            corrections.append(
                ConserveDryAir(area_weighted_mean, vertical_coordinate, precision)
            )
        if self.zero_global_mean_moisture_advection:
            corrections.append(ZeroGlobalMeanMoistureAdvection(area_weighted_mean))
        if self.moisture_budget_correction is not None:
            corrections.append(
                MoistureBudgetCorrection(
                    area_weighted_mean,
                    vertical_coordinate,
                    timestep_seconds,
                    self.moisture_budget_correction,
                    clip_frozen_precipitation=self.clip_frozen_precipitation,
                )
            )
        if self.snow_gain_cap_name is not None:
            corrections.append(SnowGainCap(self.snow_gain_cap_name, timestep_seconds))
        if self.total_energy_budget_correction is not None:
            corrections.append(
                TotalEnergyBudgetCorrection(
                    area_weighted_mean,
                    vertical_coordinate,
                    timestep_seconds,
                    self.total_energy_budget_correction.method,
                    self.total_energy_budget_correction.constant_unaccounted_heating,
                )
            )
        return AtmosphereCorrector(corrections)


class AtmosphereCorrector(CorrectionSequence):
    pass


def _seed_global_dry_air_mass(
    input_data: TensorMapping,
    corrector_state: CorrectorState | None,
    area_weighted_mean: AreaWeightedMean,
    vertical_coordinate: HasAtmosphereVerticalIntegral,
    precision: torch.dtype,
) -> CorrectorState:
    """Return a CorrectorState whose ``global_dry_air_mass`` field is set.

    If ``corrector_state`` already carries a non-None ``global_dry_air_mass``
    (e.g. seeded by a prior step's call), it is returned unchanged. Otherwise
    the reference is computed from ``input_data`` — during the first step of
    a rollout this is the initial condition.
    """
    if corrector_state is not None and corrector_state.global_dry_air_mass is not None:
        return corrector_state
    ic = AtmosphereData(input_data, vertical_coordinate)
    if ic.surface_pressure is None:
        raise ValueError("surface_pressure is required to pin the global dry-air mass")
    target = area_weighted_mean(
        ic.surface_pressure_due_to_dry_air.to(precision),
        keepdim=True,
    )
    return CorrectorState(global_dry_air_mass=target)


def _adjust_gen_dry_air_to_target(
    gen_data: TensorMapping,
    target_global_dry_air: torch.Tensor,
    area_weighted_mean: AreaWeightedMean,
    vertical_coordinate: HasAtmosphereVerticalIntegral,
    precision: torch.dtype,
) -> TensorDict:
    """Adjust gen_data's surface pressure so its global mean dry-air mass
    matches ``target_global_dry_air``.

    Adds a globally-constant correction to the dry air pressure of each column
    and then solves for the surface pressure consistent with that adjusted
    dry-air pressure given gen_data's specific total water:

        dry_air = ps - sum_k((ak_diff + bk_diff * ps) * wat_k)
        ps = (dry_air + sum_k(ak_diff * wat_k)) / (1 - sum_k(bk_diff * wat_k))
    """
    gen = AtmosphereData(gen_data, vertical_coordinate)
    if gen.surface_pressure is None:
        raise ValueError("surface_pressure is required to force dry air conservation")
    gen_dry_air = gen.surface_pressure_due_to_dry_air
    global_gen_dry_air = area_weighted_mean(gen_dry_air.to(precision), keepdim=True)
    error = global_gen_dry_air - target_global_dry_air.to(precision)
    new_gen_dry_air = gen_dry_air.to(precision) - error
    try:
        wat = gen.specific_total_water.to(precision)
    except KeyError:
        raise ValueError("specific_total_water is required for conservation")
    ak_diff = vertical_coordinate.get_ak().diff().to(precision)
    bk_diff = vertical_coordinate.get_bk().diff().to(precision)
    new_pressure = (new_gen_dry_air + (ak_diff * wat).sum(-1)) / (
        1 - (bk_diff * wat).sum(-1)
    )
    gen.set_surface_pressure(new_pressure.to(dtype=gen.surface_pressure.dtype))
    return gen.modified_data


def _force_zero_global_mean_moisture_advection(
    gen_data: TensorMapping,
    area_weighted_mean: Callable[[torch.Tensor], torch.Tensor],
) -> TensorDict:
    """
    Update the generated data so advection conserves moisture.

    Does so by adding a constant offset to the moisture advective tendency.

    Args:
        gen_data: The generated data.
        area_weighted_mean: Computes an area-weighted mean,
            removing horizontal dimensions.
    """
    gen = AtmosphereData(gen_data)

    mean_moisture_advection = area_weighted_mean(
        gen.tendency_of_total_water_path_due_to_advection,
    )
    gen.set_tendency_of_total_water_path_due_to_advection(
        gen.tendency_of_total_water_path_due_to_advection
        - mean_moisture_advection[..., None, None]
    )
    return gen.modified_data


def _clip_frozen_precipitation(gen_data: TensorMapping) -> TensorDict:
    """
    Clip the frozen precipitation rate to be at most the total precipitation rate.

    Frozen precipitation is a component of total precipitation, so its rate cannot
    physically exceed the total precipitation rate. This clips
    ``total_frozen_precipitation_rate`` to ``min(total_frozen_precipitation_rate,
    PRATEsfc)`` in each grid cell.

    If the frozen precipitation rate is not among the generated fields (i.e. it is
    not predicted), this is a no-op and returns an empty mapping.

    Args:
        gen_data: The generated data, which must contain the total precipitation
            rate when the frozen precipitation rate is predicted.
    """
    if "total_frozen_precipitation_rate" not in gen_data:
        return {}
    gen = AtmosphereData(gen_data)
    gen.set_frozen_precipitation_rate(
        torch.minimum(gen.frozen_precipitation_rate, gen.precipitation_rate)
    )
    return gen.modified_data


def _force_conserve_moisture(
    input_data: TensorMapping,
    gen_data: TensorMapping,
    area_weighted_mean: AreaWeightedMean,
    vertical_coordinate: HasAtmosphereVerticalIntegral,
    timestep_seconds: float,
    terms_to_modify: Literal[
        "precipitation",
        "evaporation",
        "advection_and_precipitation",
        "advection_and_evaporation",
    ],
) -> TensorDict:
    """
    Update the generated data to conserve moisture.

    Does so while conserving total dry air in each column.

    Assumes the global mean advective tendency of moisture is zero. This assumption
    means any existing global mean advective tendency will be set to zero
    if the advective tendency is re-computed.

    Args:
        input_data: The input data.
        gen_data: The generated data one timestep after the input data.
        area_weighted_mean: Computes an area-weighted mean,
            removing horizontal dimensions.
        vertical_coordinate: The sigma coordinates.
        timestep_seconds: Timestep of the model in seconds.
        terms_to_modify: Which terms to modify, in addition to modifying surface
            pressure to conserve dry air mass. One of:
            - "precipitation": modify precipitation only
            - "evaporation": modify evaporation only
            - "advection_and_precipitation": modify advection and precipitation
            - "advection_and_evaporation": modify advection and evaporation
    """
    input = AtmosphereData(input_data, vertical_coordinate)
    gen = AtmosphereData(gen_data, vertical_coordinate)

    gen_total_water_path = gen.total_water_path
    twp_total_tendency = (
        gen_total_water_path - input.total_water_path
    ) / timestep_seconds
    twp_tendency_global_mean = area_weighted_mean(twp_total_tendency, keepdim=True)
    evaporation_global_mean = area_weighted_mean(gen.evaporation_rate, keepdim=True)
    precipitation_global_mean = area_weighted_mean(gen.precipitation_rate, keepdim=True)
    if terms_to_modify.endswith("precipitation"):
        # We want to achieve
        #     global_mean(twp_total_tendency) = (
        #         global_mean(evaporation_rate)
        #         - global_mean(precipitation_rate)
        #     )
        # so we modify precipitation_rate to achieve this. Note we have
        # assumed the global mean advection tendency is zero.
        # First, we find the required global-mean precipitation rate
        #     new_global_precip_rate = (
        #         global_mean(evaporation_rate)
        #         - global_mean(twp_total_tendency)
        #     )
        new_precipitation_global_mean = (
            evaporation_global_mean - twp_tendency_global_mean
        )
        # Because scalar multiplication commutes with summation, we can
        # achieve this by multiplying each gridcell's precipitation rate
        # by the ratio of the new global mean to the current global mean.
        #    new_precip_rate = (
        #        new_global_precip_rate / current_global_precip_rate
        #    ) * current_precip_rate
        gen.set_precipitation_rate(
            gen.precipitation_rate
            * (new_precipitation_global_mean / precipitation_global_mean)
        )
    elif terms_to_modify.endswith("evaporation"):
        # Derived similarly as for "precipitation" case.
        new_evaporation_global_mean = (
            twp_tendency_global_mean + precipitation_global_mean
        )
        gen.set_evaporation_rate(
            gen.evaporation_rate
            * (new_evaporation_global_mean / evaporation_global_mean)
        )
    if terms_to_modify.startswith("advection"):
        # Having already corrected the global-mean budget, we recompute
        # advection based on assumption that the columnwise
        # moisture budget closes. Correcting the global mean budget first
        # is important to ensure the resulting advection has zero global mean.
        new_advection = twp_total_tendency - (
            gen.evaporation_rate - gen.precipitation_rate
        )
        gen.set_tendency_of_total_water_path_due_to_advection(new_advection)
    return gen.modified_data


def _force_conserve_total_energy(
    input_data: TensorMapping,
    gen_data: TensorMapping,
    forcing_data: TensorMapping,
    area_weighted_mean: AreaWeightedMean,
    vertical_coordinate: HasAtmosphereVerticalIntegral,
    timestep_seconds: float,
    method: Literal["constant_temperature"] = "constant_temperature",
    unaccounted_heating: float = 0.0,
) -> TensorDict:
    """Apply a correction to the generated data to conserve total energy.

    This function also inserts the unaccounted heating into the generated data.
    """
    if method != "constant_temperature":
        raise NotImplementedError(
            f"Method {method} not implemented for total energy conservation"
        )
    input = AtmosphereData(input_data, vertical_coordinate)
    forcing = AtmosphereData(forcing_data)
    required_forcing = {
        "DSWRFtoa": forcing.toa_down_sw_radiative_flux,
        "HGTsfc": forcing.surface_height,
    }
    atmosphere_data = dict(gen_data)
    for name, tensor in required_forcing.items():
        atmosphere_data[name] = tensor
    gen = AtmosphereData(atmosphere_data, vertical_coordinate)

    gen_energy_path = gen.total_energy_ace2_path
    input_energy_path = input.total_energy_ace2_path
    predicted_energy_flux_into_atmosphere = gen.net_energy_flux_into_atmosphere

    gen_energy_path_global_mean = area_weighted_mean(gen_energy_path, keepdim=True)
    input_energy_path_global_mean = area_weighted_mean(input_energy_path, keepdim=True)
    energy_flux_global_mean = area_weighted_mean(
        predicted_energy_flux_into_atmosphere, keepdim=True
    )

    desired_energy_path_global_mean = (
        input_energy_path_global_mean
        + (energy_flux_global_mean + unaccounted_heating) * timestep_seconds
    )

    energy_correction = desired_energy_path_global_mean - gen_energy_path_global_mean
    energy_to_temperature_factor = _energy_correction_factor(gen, vertical_coordinate)
    # take global mean to impose a spatially uniform temperature correction
    energy_to_temp_factor_gm = area_weighted_mean(energy_to_temperature_factor, True)
    temperature_correction = energy_correction / energy_to_temp_factor_gm

    # apply same temperature correction to all vertical layers
    air_temperature_names = gen.get_all_vertical_level_names("air_temperature")
    return {
        name: gen.data[name] + temperature_correction for name in air_temperature_names
    }


def _energy_correction_factor(
    gen: AtmosphereData, vertical_coordinate: HasAtmosphereVerticalIntegral
) -> torch.Tensor:
    """
    Compute the factor to get a vertically-uniform temperature correction that
    will lead to a desired change in the globally-averaged total energy.

    See https://www.overleaf.com/read/dqjjcvzxnfvn#d525aa.
    """
    interface_pressure = vertical_coordinate.interface_pressure(gen.surface_pressure)
    q_times_dlogp = (
        compute_layer_thickness(
            interface_pressure, gen.air_temperature, gen.specific_total_water
        )
        * GRAVITY
        / gen.air_temperature
    )
    cumulative = torch.cumsum(q_times_dlogp.flip(dims=(-1,)), dim=-1).flip(dims=(-1,))
    total_integrand = (
        SPECIFIC_HEAT_OF_DRY_AIR_CONST_VOLUME - 0.5 * q_times_dlogp + cumulative
    )
    correction_factor = vertical_coordinate.vertical_integral(
        total_integrand, gen.surface_pressure
    )
    return correction_factor


def _cap_snow_gain(
    input_data: TensorMapping,
    gen_data: TensorMapping,
    snow_amount_name: str,
    timestep_seconds: float,
) -> TensorDict:
    """
    Cap the generated snow amount at the input snow amount plus frozen
    precipitation over the timestep.

    Where the input snow amount is NaN the generated value is returned unchanged.

    Args:
        input_data: The input data, which must contain the snow amount.
        gen_data: The generated data, which must contain the snow amount and the
            frozen precipitation rate.
        snow_amount_name: Name of the snow amount field, in kg/m**2.
        timestep_seconds: Timestep in seconds.
    """
    if "total_frozen_precipitation_rate" not in gen_data:
        raise ValueError(
            "snow_gain_cap_name is set, but total_frozen_precipitation_rate is not "
            "predicted."
        )
    frozen_precipitation = AtmosphereData(gen_data).frozen_precipitation_rate
    cap = input_data[snow_amount_name] + frozen_precipitation * timestep_seconds
    gen_snow = gen_data[snow_amount_name]
    capped = torch.where(torch.isnan(cap), gen_snow, torch.minimum(gen_snow, cap))
    return {snow_amount_name: capped}
