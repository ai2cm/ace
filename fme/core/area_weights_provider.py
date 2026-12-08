import abc
import logging
from collections.abc import Mapping, Sequence
from typing import Any

import torch

from fme.core.constants import SPHERE_AREA_M2
from fme.core.device import get_device

_RTOL = 1e-5

PER_CELL_AREA_NAMES = frozenset(
    {
        "net_energy_flux_into_ocean_column",
        "hfds_total_area",
        "implied_tendency_of_ocean_heat_content_due_to_advection",
        "ocean_salt_content",
        "ocean_salt_content_tendency",
        "implied_tendency_of_ocean_salt_content_due_to_advection",
        "net_virtual_salt_flux_into_ocean_column",
        "net_salt_flux_into_ocean_column",
        "sea_ice_fraction",
        "sea_surface_fraction",
    }
)
"""Names whose values are per unit total cell area, not per unit ocean area."""

PER_CELL_AREA_PREFIXES = ("interval_average_sea_ice_fraction",)

AREA_WEIGHT_NAMES = ("areacello", "sea_surface_fraction")
"""Dataset variables an ``AreaWeightsProvider`` is built from."""

CHECKPOINT_KEY = "area_weights_provider"
"""Key of the provider state in a serialized ``DatasetInfo``."""

OCEAN_KEY = "ocean"
CELL_KEY = "cell"


def is_per_cell_area(name: str | None) -> bool:
    if name is None:
        return False
    return name in PER_CELL_AREA_NAMES or name.startswith(PER_CELL_AREA_PREFIXES)


class AreaWeightsProviderABC(abc.ABC):
    @property
    @abc.abstractmethod
    def is_null(self) -> bool:
        """True if reductions use latitude weights."""
        ...

    @abc.abstractmethod
    def weights_by_key(self) -> Mapping[str, torch.Tensor]:
        """2-D (lat, lon) weights, keyed by ``weight_key``. Empty if null."""
        ...

    @abc.abstractmethod
    def weight_key(self, name: str | None) -> str:
        """Key in ``weights_by_key`` of the weights for a variable name."""
        ...

    def get_area_weights(self, name: str | None) -> torch.Tensor | None:
        """2-D (lat, lon) weights for a variable name, or None for latitude
        weights.
        """
        if self.is_null:
            return None
        return self.weights_by_key()[self.weight_key(name)]

    @abc.abstractmethod
    def to(self, device: str) -> "AreaWeightsProviderABC": ...

    @abc.abstractmethod
    def get_state(self) -> dict[str, Any] | None: ...

    def merge(self, other: "AreaWeightsProviderABC") -> "AreaWeightsProviderABC":
        """Combine the providers of two datasets merged along variables.

        Null + P -> P, P + P -> P, P + Q (unequal) -> ValueError.
        """
        if other.is_null:
            return self
        if self.is_null:
            return other
        if self != other:
            raise ValueError(
                "Merged datasets have different area weights (areacello and "
                "sea_surface_fraction)."
            )
        return self


class _NullAreaWeightsProvider(AreaWeightsProviderABC):
    @property
    def is_null(self) -> bool:
        return True

    def weights_by_key(self) -> Mapping[str, torch.Tensor]:
        return {}

    def weight_key(self, name: str | None) -> str:
        raise ValueError("NullAreaWeightsProvider has no weights.")

    def to(self, device: str) -> "_NullAreaWeightsProvider":
        return self

    def get_state(self) -> None:
        return None

    def __eq__(self, other) -> bool:
        return isinstance(other, _NullAreaWeightsProvider)

    def __hash__(self) -> int:
        return hash(_NullAreaWeightsProvider)

    def __repr__(self) -> str:
        return "NullAreaWeightsProvider"


NullAreaWeightsProvider = _NullAreaWeightsProvider()


def _allclose(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.shape != b.shape:
        return False
    # atol=0: weights are O(1/n_cells), far below default atol
    return torch.allclose(a.cpu(), b.cpu().to(a.dtype), rtol=_RTOL, atol=0.0)


def _check_2d_finite(name: str, tensor: torch.Tensor) -> None:
    if tensor.ndim != 2:
        raise ValueError(
            f"{name} must be 2-D (lat, lon), got shape {tuple(tensor.shape)}"
        )
    if not torch.isfinite(tensor).all():
        raise ValueError(f"{name} must be finite.")


class AreaWeightsProvider(AreaWeightsProviderABC):
    """
    Per-variable area weights for area-weighted reductions on a lat-lon grid.

    Built from the time-invariant dataset variables ``areacello`` (cell area,
    m2) and ``sea_surface_fraction`` (1)::

        J: horizontal cell index
        w_J(name) = areacello_J * 1[sea_surface_fraction_J > 0] / SPHERE_AREA_M2
                        if is_per_cell_area(name)
                  = areacello_J * sea_surface_fraction_J / SPHERE_AREA_M2
                        otherwise, and for name None
        <x>_name = sum_J(w_J(name) * mask_J * x_J) / sum_J(w_J(name) * mask_J)

    where ``mask_J`` is the mask the ``SpatialMaskProvider`` returns for the
    variable name. Per-ocean-area names (the default) are averaged over ocean
    area; names in ``PER_CELL_AREA_NAMES`` (values per unit total cell area)
    over the total area of cells with any ocean. In both cases
    ``area_weighted_sum(x, name) * SPHERE_AREA_M2`` is the global integral of
    x in m2.

    Args:
        areacello: 2-D (lat, lon) cell area, finite.
        sea_surface_fraction: 2-D (lat, lon) ocean fraction of each cell,
            finite, same shape as ``areacello``.
    """

    def __init__(self, areacello: torch.Tensor, sea_surface_fraction: torch.Tensor):
        _check_2d_finite("areacello", areacello)
        _check_2d_finite("sea_surface_fraction", sea_surface_fraction)
        if areacello.shape != sea_surface_fraction.shape:
            raise ValueError(
                f"areacello shape {tuple(areacello.shape)} differs from "
                f"sea_surface_fraction shape {tuple(sea_surface_fraction.shape)}"
            )
        self._areacello = areacello
        self._sea_surface_fraction = sea_surface_fraction
        wet = (sea_surface_fraction > 0).to(areacello.dtype)
        self._weights = {
            OCEAN_KEY: areacello * sea_surface_fraction / SPHERE_AREA_M2,
            CELL_KEY: areacello * wet / SPHERE_AREA_M2,
        }

    @property
    def is_null(self) -> bool:
        return False

    def weights_by_key(self) -> Mapping[str, torch.Tensor]:
        return self._weights

    def weight_key(self, name: str | None) -> str:
        return CELL_KEY if is_per_cell_area(name) else OCEAN_KEY

    def to(self, device: str) -> "AreaWeightsProvider":
        return AreaWeightsProvider(
            self._areacello.to(device), self._sea_surface_fraction.to(device)
        )

    def get_state(self) -> dict[str, Any]:
        return {
            "areacello": self._areacello,
            "sea_surface_fraction": self._sea_surface_fraction,
        }

    @classmethod
    def from_state(cls, state: dict[str, Any]) -> "AreaWeightsProvider":
        return cls(
            state["areacello"].to(get_device(), copy=True),
            state["sea_surface_fraction"].to(get_device(), copy=True),
        )

    def __eq__(self, other) -> bool:
        if not isinstance(other, AreaWeightsProvider):
            return False
        return _allclose(self._areacello, other._areacello) and _allclose(
            self._sea_surface_fraction, other._sea_surface_fraction
        )

    def __repr__(self) -> str:
        return f"AreaWeightsProvider(shape={tuple(self._areacello.shape)})"


class LegacyAreaWeightsProvider(AreaWeightsProviderABC):
    """
    Area weights restored from a checkpoint that stores one weight
    ``areacello * sea_surface_fraction / SPHERE_AREA_M2`` for every variable.

    Names whose values are per unit total cell area (``PER_CELL_AREA_NAMES``)
    count the sea surface fraction twice under these weights.

    Args:
        area_weights: 2-D (lat, lon) tensor of non-negative, finite weights.
    """

    def __init__(self, area_weights: torch.Tensor):
        _check_2d_finite("area_weights", area_weights)
        self._area_weights = area_weights

    @property
    def is_null(self) -> bool:
        return False

    def weights_by_key(self) -> Mapping[str, torch.Tensor]:
        return {OCEAN_KEY: self._area_weights}

    def weight_key(self, name: str | None) -> str:
        return OCEAN_KEY

    def to(self, device: str) -> "LegacyAreaWeightsProvider":
        return LegacyAreaWeightsProvider(self._area_weights.to(device))

    def get_state(self) -> dict[str, Any]:
        return {"area_weights": self._area_weights}

    @classmethod
    def from_state(cls, state: dict[str, Any]) -> "LegacyAreaWeightsProvider":
        return cls(state["area_weights"].to(get_device(), copy=True))

    def __eq__(self, other) -> bool:
        if not isinstance(other, LegacyAreaWeightsProvider):
            return False
        return _allclose(self._area_weights, other._area_weights)

    def __repr__(self) -> str:
        return f"LegacyAreaWeightsProvider(shape={tuple(self._area_weights.shape)})"


def area_weights_provider_from_state(
    state: dict[str, Any] | None,
) -> AreaWeightsProviderABC:
    if state is None:
        return NullAreaWeightsProvider
    if "areacello" in state:
        return AreaWeightsProvider.from_state(state)
    logging.warning(
        "Restoring area weights that apply areacello * sea_surface_fraction to "
        "every variable; means of variables per unit total cell area count the "
        f"sea surface fraction twice: {sorted(PER_CELL_AREA_NAMES)} and names "
        f"starting with {PER_CELL_AREA_PREFIXES}."
    )
    return LegacyAreaWeightsProvider.from_state(state)


def area_weighting_label(provider: AreaWeightsProviderABC) -> str:
    """Short label of how a provider weights area-weighted reductions."""
    if provider.is_null:
        return "cos_lat"
    if isinstance(provider, LegacyAreaWeightsProvider):
        return "ocean_area_all_names"
    return "per_name"


def store_null_reason(missing_names: Sequence[str]) -> str:
    """Why a dataset store gives latitude weights, from the area weight names
    it lacks.
    """
    if not missing_names:
        return (
            "areacello and sea_surface_fraction are in different merged source datasets"
        )
    return f"the dataset lacks {' and '.join(missing_names)}"


def checkpoint_null_reason(dataset_info_state: Mapping[str, Any]) -> str:
    """Why a checkpoint's dataset info gives latitude weights."""
    if CHECKPOINT_KEY not in dataset_info_state:
        return f"the checkpoint has no {CHECKPOINT_KEY}"
    return f"the checkpoint's {CHECKPOINT_KEY} is None"


def area_weighting_message(
    provider: AreaWeightsProviderABC,
    null_reason: str | None,
    source: str,
    realm: str | None = None,
) -> str:
    """One-line description of the area weights a realm uses and why."""
    label = area_weighting_label(provider)
    if provider.is_null:
        reason = null_reason or "no area weights were given"
        weights = f"cos(lat), because {reason}"
    elif isinstance(provider, LegacyAreaWeightsProvider):
        weights = (
            "areacello x sea_surface_fraction for every name "
            "(checkpoint from before per-name weights)"
        )
    else:
        weights = (
            "areacello x sea_surface_fraction; per-cell-area names "
            "areacello x 1[sea_surface_fraction > 0]"
        )
    where = f"{realm}, from {source}" if realm else f"from {source}"
    return f"Area weights ({where}): area_weighting={label}, {weights}."


def log_area_weighting(
    provider: AreaWeightsProviderABC,
    null_reason: str | None,
    source: str,
    realm: str | None = None,
) -> None:
    logging.info(area_weighting_message(provider, null_reason, source, realm))
