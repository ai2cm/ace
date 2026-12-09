import datetime
import logging
from collections.abc import Mapping
from typing import Any

import torch

from fme.core.area_weights_provider import (
    CHECKPOINT_KEY,
    PER_CELL_AREA_NAMES,
    PER_CELL_AREA_PREFIXES,
    AreaWeightsProvider,
    AreaWeightsProviderABC,
    LegacyAreaWeightsProvider,
    NullAreaWeightsProvider,
    checkpoint_null_reason,
    log_area_weighting,
)
from fme.core.atmosphere_data import HasAtmosphereVerticalIntegral
from fme.core.coordinates import (
    HorizontalCoordinates,
    NullVerticalCoordinate,
    SerializableHorizontalCoordinates,
    SerializableVerticalCoordinate,
    VerticalCoordinate,
)
from fme.core.dataset.data_typing import VariableMetadata
from fme.core.dataset.utils import decode_timestep, encode_timestep
from fme.core.dataset_info_errors import IncompatibleDatasetInfo, MissingDatasetInfo
from fme.core.gridded_ops import GriddedOperations
from fme.core.ocean_data import HasOceanDepthIntegral
from fme.core.spatial_mask_provider import (
    NullSpatialMaskProvider,
    SpatialMaskProvider,
    SpatialMaskProviderABC,
)

__all__ = ["DatasetInfo", "IncompatibleDatasetInfo", "MissingDatasetInfo"]


class DatasetInfo:
    """
    Information about a dataset.

    Generally this is used to provide static information about a training dataset
    when initializing a model, and to validate the compatibility of a model's training
    dataset against inference datasets.

    Its API is meant to support type-safe attribute access in cases where data
    may or may not be available. If data is not available, a MissingDatasetInfo
    exception is raised.
    """

    def __init__(
        self,
        horizontal_coordinates: HorizontalCoordinates | None = None,
        vertical_coordinate: VerticalCoordinate | None = None,
        spatial_mask_provider: SpatialMaskProvider | None = None,
        timestep: datetime.timedelta | None = None,
        variable_metadata: Mapping[str, VariableMetadata] | None = None,
        gridded_operations: GriddedOperations | None = None,
        img_shape: tuple[int, int] | None = None,
        all_labels: set[str] | None = None,
        area_weights_provider: AreaWeightsProviderABC | None = None,
        area_weights_null_reason: str | None = None,
    ):
        self._horizontal_coordinates = horizontal_coordinates
        self._vertical_coordinate = vertical_coordinate
        self._spatial_mask_provider = spatial_mask_provider
        self._timestep = timestep
        self._variable_metadata = variable_metadata
        if all_labels is None:
            all_labels = set()
        self._all_labels = all_labels
        if area_weights_provider is None or area_weights_provider.is_null:
            self._area_weights_provider: AreaWeightsProviderABC | None = None
            self._area_weights_null_reason = area_weights_null_reason
        else:
            self._area_weights_provider = area_weights_provider
            self._area_weights_null_reason = None

        # The gridded_operations and img_shape arguments are only provided for backwards
        # compatibility with older serialized states that have these attributes instead
        # of horizontal_coordinates.
        if gridded_operations is not None and horizontal_coordinates is not None:
            msg = "Cannot provide both gridded_operations and horizontal_coordinates. "
            raise ValueError(msg)
        self._gridded_operations = gridded_operations
        if img_shape is not None and horizontal_coordinates is not None:
            msg = "Cannot provide both img_shape and horizontal_coordinates. "
            raise ValueError(msg)
        self._img_shape = img_shape

    def __eq__(self, other) -> bool:
        if not isinstance(other, DatasetInfo):
            return False
        return (
            self._img_shape == other._img_shape
            and self._gridded_operations == other._gridded_operations
            and self._horizontal_coordinates == other._horizontal_coordinates
            and self._vertical_coordinate == other._vertical_coordinate
            and self._spatial_mask_provider == other._spatial_mask_provider
            and self._area_weights_provider == other._area_weights_provider
            and self._timestep == other._timestep
            and self._variable_metadata == other._variable_metadata
        )

    def __repr__(self) -> str:
        return (
            f"DatasetInfo( "
            f"horizontal_coordinates={self._horizontal_coordinates}, "
            f"vertical_coordinate={self._vertical_coordinate}, "
            f"timestep={self._timestep}), "
            f"spatial_mask_provider={self._spatial_mask_provider}, "
            f"area_weights_provider={self._area_weights_provider}, "
            f"variable_metadata={self._variable_metadata}, "
            f"all_labels={self._all_labels})"
        )

    def assert_compatible_with(self, other: "DatasetInfo"):
        issues = []
        if (
            self._horizontal_coordinates is not None
            and other._horizontal_coordinates is not None
        ):
            if self._horizontal_coordinates != other._horizontal_coordinates:
                issues.append(
                    f"horizontal_coordinates is not compatible, "
                    f"{self._horizontal_coordinates} != {other._horizontal_coordinates}"
                )
        if (
            self._vertical_coordinate is not None
            and other._vertical_coordinate is not None
        ) and not (
            isinstance(self._vertical_coordinate, NullVerticalCoordinate)
            or isinstance(other._vertical_coordinate, NullVerticalCoordinate)
        ):
            if self._vertical_coordinate != other._vertical_coordinate:
                issues.append(
                    f"vertical_coordinate is not compatible, "
                    f"{self._vertical_coordinate} != {other._vertical_coordinate}"
                )
        if (
            self._spatial_mask_provider is not None
            and other._spatial_mask_provider is not None
        ):
            try:
                self._spatial_mask_provider.assert_compatible_with(
                    other._spatial_mask_provider
                )
            except AssertionError as e:
                issues.append(f"spatial_mask_provider is not compatible: {e}")
        if self._timestep is not None:
            if self._timestep != other._timestep:
                issues.append(
                    f"timestep is not compatible, {self._timestep} != {other._timestep}"
                )
        metadata_conflicts = get_keys_with_conflicts(
            self._variable_metadata, other._variable_metadata
        )
        for key, (a, b) in metadata_conflicts.items():
            logging.warning(
                "DatasetInfo has different metadata from other DatasetInfo for key "
                f"{key}: {a} != {b}"
            )
        if issues:
            raise IncompatibleDatasetInfo(
                "DatasetInfo is not compatible with other DatasetInfo:\n"
                + "\n".join(issues)
            )

    @property
    def all_labels(self) -> set[str]:
        return self._all_labels

    @property
    def img_shape(self) -> tuple[int, int]:
        if self._img_shape is not None:
            return self._img_shape
        if self._horizontal_coordinates is None:
            raise MissingDatasetInfo("horizontal_coordinates")
        result = self._horizontal_coordinates.shape[-2:]
        assert len(result) == 2  # for a happy mypy
        return result

    @property
    def gridded_operations(self) -> GriddedOperations:
        return self.get_gridded_operations()

    def get_gridded_operations(
        self, use_area_weights_provider: bool = True
    ) -> GriddedOperations:
        """
        Args:
            use_area_weights_provider: If False, area-weighted reductions use
                latitude weights even when an area weights provider is present.
        """
        if self._gridded_operations is not None:
            return self._gridded_operations
        if self._horizontal_coordinates is None:
            raise MissingDatasetInfo("horizontal_coordinates")
        if self._spatial_mask_provider is None:
            mp: SpatialMaskProviderABC = NullSpatialMaskProvider
        else:
            mp = self._spatial_mask_provider
        if use_area_weights_provider:
            awp = self.area_weights_provider
        else:
            awp = NullAreaWeightsProvider
        return self._horizontal_coordinates.get_gridded_operations(
            spatial_mask_provider=mp, area_weights_provider=awp
        )

    @property
    def horizontal_coordinates(self) -> HorizontalCoordinates:
        if self._horizontal_coordinates is None:
            raise MissingDatasetInfo("horizontal_coordinates")
        return self._horizontal_coordinates

    @property
    def lat_1d(self) -> torch.Tensor:
        if self._horizontal_coordinates is None:
            raise MissingDatasetInfo("horizontal_coordinates")
        return self._horizontal_coordinates.lat_1d

    @property
    def vertical_coordinate(self) -> VerticalCoordinate:
        if self._vertical_coordinate is None:
            raise MissingDatasetInfo("vertical_coordinate")
        return self._vertical_coordinate

    @property
    def atmosphere_vertical_coordinate(self) -> HasAtmosphereVerticalIntegral | None:
        if isinstance(self._vertical_coordinate, HasAtmosphereVerticalIntegral):
            return self._vertical_coordinate
        elif isinstance(self._vertical_coordinate, NullVerticalCoordinate):
            return None
        raise RuntimeError(
            f"{self._vertical_coordinate} cannot be used as an atmosphere vertical "
            "coordinate."
        )

    @property
    def ocean_vertical_coordinate(self) -> HasOceanDepthIntegral | None:
        if isinstance(self._vertical_coordinate, HasOceanDepthIntegral):
            return self._vertical_coordinate
        elif isinstance(self._vertical_coordinate, NullVerticalCoordinate):
            return None
        raise RuntimeError(
            f"{self._vertical_coordinate} cannot be used as an ocean vertical "
            "coordinate."
        )

    @property
    def spatial_mask_provider(self) -> SpatialMaskProvider:
        if self._spatial_mask_provider is None:
            raise MissingDatasetInfo("spatial_mask_provider")
        return self._spatial_mask_provider

    @property
    def area_weights_provider(self) -> AreaWeightsProviderABC:
        if self._area_weights_provider is None:
            return NullAreaWeightsProvider
        return self._area_weights_provider

    @property
    def area_weights_null_reason(self) -> str | None:
        """Why the area weights are latitude weights, if they are."""
        return self._area_weights_null_reason

    def log_area_weighting(self, source: str, realm: str | None = None) -> None:
        log_area_weighting(
            self.area_weights_provider, self._area_weights_null_reason, source, realm
        )

    @property
    def timestep(self) -> datetime.timedelta:
        if self._timestep is None:
            raise MissingDatasetInfo("timestep")
        return self._timestep

    @property
    def variable_metadata(self) -> Mapping[str, VariableMetadata]:
        if self._variable_metadata is None:
            return {}
        return self._variable_metadata

    def update_variable_metadata(
        self, new_metadata: Mapping[str, VariableMetadata] | None
    ) -> "DatasetInfo":
        """
        Return a new DatasetInfo with the variable metadata updated.
        """
        return DatasetInfo(
            horizontal_coordinates=self._horizontal_coordinates,
            vertical_coordinate=self._vertical_coordinate,
            spatial_mask_provider=self._spatial_mask_provider,
            timestep=self._timestep,
            variable_metadata=new_metadata,
            gridded_operations=self._gridded_operations,
            img_shape=self._img_shape,
            all_labels=self._all_labels,
            area_weights_provider=self._area_weights_provider,
            area_weights_null_reason=self._area_weights_null_reason,
        )

    def with_area_weights_provider(
        self,
        area_weights_provider: AreaWeightsProviderABC,
        area_weights_null_reason: str | None = None,
    ) -> "DatasetInfo":
        """
        Return a new DatasetInfo with the area weights provider, and the
        reason it is null, replaced.
        """
        return DatasetInfo(
            horizontal_coordinates=self._horizontal_coordinates,
            vertical_coordinate=self._vertical_coordinate,
            spatial_mask_provider=self._spatial_mask_provider,
            timestep=self._timestep,
            variable_metadata=self._variable_metadata,
            gridded_operations=self._gridded_operations,
            img_shape=self._img_shape,
            all_labels=self._all_labels,
            area_weights_provider=area_weights_provider,
            area_weights_null_reason=area_weights_null_reason,
        )

    def get_state(self) -> dict[str, Any]:
        if self._gridded_operations is not None:
            gridded_operations = self._gridded_operations.get_state()
        else:
            gridded_operations = None
        if self._img_shape is not None:
            img_shape = self._img_shape
        else:
            img_shape = None
        if self._horizontal_coordinates is None:
            horizontal_coordinates = None
        else:
            horizontal_coordinates = self._horizontal_coordinates.get_state()
        if self._vertical_coordinate is None:
            vertical_coordinate = None
        else:
            vertical_coordinate = self._vertical_coordinate.as_dict()
        if self._spatial_mask_provider is None:
            spatial_mask_provider = None
        else:
            spatial_mask_provider = self._spatial_mask_provider.get_state()
        if self._timestep is None:
            timestep = None
        else:
            timestep = encode_timestep(self._timestep)
        return {
            "horizontal_coordinates": horizontal_coordinates,
            "vertical_coordinate": vertical_coordinate,
            "mask_provider": spatial_mask_provider,
            "timestep": timestep,
            "variable_metadata": self._variable_metadata,
            "gridded_operations": gridded_operations,
            "img_shape": img_shape,
            "all_labels": list(self._all_labels),
            CHECKPOINT_KEY: self.area_weights_provider.get_state(),
        }

    @classmethod
    def from_state(cls, state: dict[str, Any]) -> "DatasetInfo":
        if state.get("gridded_operations") is not None:
            # this is for backwards compatibility with older serialized states
            if state.get("horizontal_coordinates") is not None:
                raise ValueError(
                    "Cannot have both 'gridded_operations' and "
                    "'horizontal_coordinates' in state."
                )
            gridded_ops = GriddedOperations.from_state(state["gridded_operations"])
        else:
            gridded_ops = None
        if state.get("img_shape") is not None:
            # this is for backwards compatibility with older serialized states
            if state.get("horizontal_coordinates") is not None:
                raise ValueError(
                    "Cannot have both 'img_shape' and "
                    "'horizontal_coordinates' in state."
                )
            img_shape = state["img_shape"]
        else:
            img_shape = None
        if state.get("horizontal_coordinates") is not None:
            horizontal_coordinates = SerializableHorizontalCoordinates.from_state(
                state["horizontal_coordinates"]
            )
        else:
            horizontal_coordinates = None
        if state.get("vertical_coordinate") is not None:
            vertical_coordinate = SerializableVerticalCoordinate.from_state(
                state["vertical_coordinate"]
            )
        else:
            vertical_coordinate = None
        if state.get("mask_provider") is not None:
            spatial_mask_provider = SpatialMaskProvider.from_state(
                state["mask_provider"]
            )
        else:
            spatial_mask_provider = None
        area_weights_state = state.get(CHECKPOINT_KEY)
        if area_weights_state is None:
            area_weights_provider: AreaWeightsProviderABC = NullAreaWeightsProvider
        elif "areacello" in area_weights_state:
            area_weights_provider = AreaWeightsProvider.from_state(area_weights_state)
        else:
            logging.warning(
                "Restoring area weights that apply areacello * sea_surface_fraction "
                "to every variable; means of variables per unit total cell area "
                f"count the sea surface fraction twice: {sorted(PER_CELL_AREA_NAMES)} "
                f"and names starting with {PER_CELL_AREA_PREFIXES}."
            )
            area_weights_provider = LegacyAreaWeightsProvider.from_state(
                area_weights_state
            )
        if state.get("timestep") is not None:
            timestep = decode_timestep(state["timestep"])
        else:
            timestep = None
        variable_metadata = state.get("variable_metadata")
        return cls(
            horizontal_coordinates=horizontal_coordinates,
            vertical_coordinate=vertical_coordinate,
            spatial_mask_provider=spatial_mask_provider,
            timestep=timestep,
            variable_metadata=variable_metadata,
            gridded_operations=gridded_ops,
            img_shape=img_shape,
            all_labels=set(state.get("all_labels", [])),
            area_weights_provider=area_weights_provider,
            area_weights_null_reason=checkpoint_null_reason(state),
        )


def get_keys_with_conflicts(
    a: Mapping[str, VariableMetadata] | None,
    b: Mapping[str, VariableMetadata] | None,
) -> Mapping[str, tuple[VariableMetadata, VariableMetadata]]:
    """
    Get the return the keys where the values in the two dictionaries are different.
    """
    a = a or {}
    b = b or {}
    keys_with_conflicts = {}
    for key in a.keys() & b.keys():
        if a[key] != b[key]:
            keys_with_conflicts[key] = (a[key], b[key])
    return keys_with_conflicts
