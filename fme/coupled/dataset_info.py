from typing import Any, Literal

from fme.core.dataset_info import DatasetInfo, MissingDatasetInfo
from fme.core.spatial_masking import HasGetSpatialMask
from fme.coupled.data_loading.data_typing import CoupledHorizontalCoordinates


class MissingCoupledDatasetInfo(ValueError):
    def __init__(self, info: str):
        super().__init__(
            f"Dataset used for initialization is missing required information: {info}"
        )


class CoupledDatasetInfo:
    def __init__(
        self,
        ocean: DatasetInfo,
        atmosphere: DatasetInfo,
    ):
        self.ocean = ocean
        self.atmosphere = atmosphere

    def with_area_weights_providers(
        self, source: "CoupledDatasetInfo"
    ) -> "CoupledDatasetInfo":
        """
        Return a new CoupledDatasetInfo with the ocean and atmosphere area
        weights providers taken from ``source``.
        """
        return CoupledDatasetInfo(
            ocean=self.ocean.with_area_weights_provider(
                source.ocean.area_weights_provider,
                source.ocean.area_weights_null_reason,
            ),
            atmosphere=self.atmosphere.with_area_weights_provider(
                source.atmosphere.area_weights_provider,
                source.atmosphere.area_weights_null_reason,
            ),
        )

    def log_area_weighting(self, source: str) -> None:
        self.ocean.log_area_weighting(source, realm="ocean")
        self.atmosphere.log_area_weighting(source, realm="atmosphere")

    @property
    def ocean_spatial_mask_provider(self) -> HasGetSpatialMask:
        try:
            return self.ocean.spatial_mask_provider
        except MissingDatasetInfo as err:
            raise MissingCoupledDatasetInfo("ocean_spatial_mask_provider") from err

    def __eq__(self, other):
        if not isinstance(other, CoupledDatasetInfo):
            return False
        return self.ocean == other.ocean and self.atmosphere == other.atmosphere

    def get_state(self) -> dict[Literal["ocean", "atmosphere"], dict[str, Any]]:
        return {
            "ocean": self.ocean.get_state(),
            "atmosphere": self.atmosphere.get_state(),
        }

    @property
    def horizontal_coordinates(self) -> CoupledHorizontalCoordinates:
        return CoupledHorizontalCoordinates(
            ocean=self.ocean.horizontal_coordinates,
            atmosphere=self.atmosphere.horizontal_coordinates,
        )

    @classmethod
    def from_state(
        cls, state: dict[Literal["ocean", "atmosphere"], dict[str, Any]]
    ) -> "CoupledDatasetInfo":
        return cls(
            ocean=DatasetInfo.from_state(state["ocean"]),
            atmosphere=DatasetInfo.from_state(state["atmosphere"]),
        )

    def update_variable_metadata(
        self, variable_metadata: dict[str, Any]
    ) -> "CoupledDatasetInfo":
        """
        Update the variable metadata for both ocean and atmosphere datasets.
        """
        return CoupledDatasetInfo(
            ocean=self.ocean.update_variable_metadata(variable_metadata),
            atmosphere=self.atmosphere.update_variable_metadata(variable_metadata),
        )
