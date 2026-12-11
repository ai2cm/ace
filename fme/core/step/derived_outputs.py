"""Deterministic diagnostic outputs derived from the network's outputs inside a
step, before the corrector runs.

Currently one derivation is supported: specific total water from a prognostic
relative humidity (``q_from_rh``), so a model can carry ``relative_humidity_<k>``
as its prognostic moisture variable at chosen levels while the corrector and
derived variables still see ``specific_total_water_<k>`` on every level.
"""

import dataclasses
from collections.abc import Collection

from fme.core.coordinates import HybridSigmaPressureCoordinate, VerticalCoordinate
from fme.core.corrector.output import CorrectorDiagnostics
from fme.core.dataset_info import DatasetInfo
from fme.core.dataset_info_errors import MissingDatasetInfo
from fme.core.device import get_device
from fme.core.humidity import (
    layer_mean_pressure,
    relative_humidity_from_specific_total_water,
    specific_total_water_from_relative_humidity,
)
from fme.core.typing_ import TensorDict, TensorMapping

RELATIVE_HUMIDITY_PREFIX = "relative_humidity_"
TEMPERATURE_PREFIX = "air_temperature_"
TOTAL_WATER_PREFIX = "specific_total_water_"
SURFACE_PRESSURE_NAME = "PRESsfc"


@dataclasses.dataclass
class QFromRelativeHumidityConfig:
    """
    Derive ``specific_total_water_<k>`` from a prognostic
    ``relative_humidity_<k>`` at the given levels.

    At each step, ``specific_total_water_<k> = relative_humidity_<k> *
    q_sat(air_temperature_<k>, layer-mean pressure)`` is computed from the
    denormalized network outputs (Bolton saturation over liquid water, layer
    pressure from ``PRESsfc`` and the hybrid sigma-pressure coordinate, no
    clipping) and added to the output before the corrector runs. The derived
    fields are diagnostic outputs: they are not network channels, are not
    normalized, and are not in the loss. If the corrector modifies
    ``specific_total_water_<k>``, ``air_temperature_<k>`` or ``PRESsfc``,
    ``relative_humidity_<k>`` is recomputed from the corrected fields, so the
    correction carries into the next step's prognostic relative humidity.

    Parameters:
        levels: Vertical layer indices at which to derive specific total water.
            For each level ``k``, ``relative_humidity_<k>`` must be in both
            ``in_names`` and ``out_names``, ``specific_total_water_<k>`` in
            neither, and ``air_temperature_<k>`` and ``PRESsfc`` in
            ``out_names``.
    """

    levels: list[int]

    def __post_init__(self):
        if len(self.levels) == 0:
            raise ValueError("q_from_rh.levels must not be empty")
        if len(set(self.levels)) != len(self.levels):
            raise ValueError(f"q_from_rh.levels must be unique, got {self.levels}")
        for k in self.levels:
            if k < 0:
                raise ValueError(
                    f"q_from_rh.levels must be non-negative, got {self.levels}"
                )

    @property
    def derived_names(self) -> list[str]:
        return [f"{TOTAL_WATER_PREFIX}{k}" for k in self.levels]

    @property
    def relative_humidity_names(self) -> list[str]:
        return [f"{RELATIVE_HUMIDITY_PREFIX}{k}" for k in self.levels]

    def validate_names(self, in_names: Collection[str], out_names: Collection[str]):
        for k in self.levels:
            rh = f"{RELATIVE_HUMIDITY_PREFIX}{k}"
            q = f"{TOTAL_WATER_PREFIX}{k}"
            temperature = f"{TEMPERATURE_PREFIX}{k}"
            if rh not in in_names or rh not in out_names:
                raise ValueError(
                    f"q_from_rh level {k} requires '{rh}' in both in_names and "
                    "out_names"
                )
            if q in in_names or q in out_names:
                raise ValueError(
                    f"q_from_rh level {k} derives '{q}', so it must not be in "
                    "in_names or out_names"
                )
            for name in (temperature, SURFACE_PRESSURE_NAME):
                if name not in out_names:
                    raise ValueError(
                        f"q_from_rh level {k} requires '{name}' in out_names"
                    )

    def build(self, vertical_coordinate: VerticalCoordinate) -> "QFromRelativeHumidity":
        if not isinstance(vertical_coordinate, HybridSigmaPressureCoordinate):
            raise ValueError(
                "derived_outputs.q_from_rh requires a hybrid sigma-pressure "
                f"vertical coordinate, got {type(vertical_coordinate).__name__}."
            )
        n_layers = len(vertical_coordinate) - 1
        for k in self.levels:
            if k >= n_layers:
                raise ValueError(
                    f"derived_outputs.q_from_rh level {k} is out of range: the "
                    f"vertical coordinate has {n_layers} layers."
                )
        return QFromRelativeHumidity(
            levels=list(self.levels),
            vertical_coordinate=vertical_coordinate.to(get_device()),
        )


class QFromRelativeHumidity:
    """Converts between relative humidity and specific total water at a fixed
    set of levels. See ``QFromRelativeHumidityConfig``.
    """

    def __init__(
        self,
        levels: list[int],
        vertical_coordinate: HybridSigmaPressureCoordinate,
    ):
        self.levels = levels
        self._vertical_coordinate = vertical_coordinate

    def _source_names(self, k: int) -> tuple[str, str]:
        return f"{TEMPERATURE_PREFIX}{k}", SURFACE_PRESSURE_NAME

    def has_sources(self, data: TensorMapping) -> bool:
        """Whether ``data`` holds relative humidity, temperature and surface
        pressure for every level, so specific total water can be derived.
        """
        for k in self.levels:
            names = (f"{RELATIVE_HUMIDITY_PREFIX}{k}", *self._source_names(k))
            if any(name not in data for name in names):
                return False
        return True

    def add_specific_total_water(self, data: TensorMapping) -> TensorDict:
        """Return a copy of ``data`` with ``specific_total_water_<k>`` derived
        from ``relative_humidity_<k>`` at every level. Stays on the autograd
        graph.
        """
        layer_pressure = layer_mean_pressure(
            self._vertical_coordinate, data[SURFACE_PRESSURE_NAME]
        )
        result = dict(data)
        for k in self.levels:
            result[f"{TOTAL_WATER_PREFIX}{k}"] = (
                specific_total_water_from_relative_humidity(
                    data[f"{RELATIVE_HUMIDITY_PREFIX}{k}"],
                    data[f"{TEMPERATURE_PREFIX}{k}"],
                    layer_pressure[..., k],
                )
            )
        return result

    def write_back_relative_humidity(
        self,
        corrected: TensorMapping,
        pre_corrector: TensorMapping,
        diagnostics: CorrectorDiagnostics,
    ) -> tuple[TensorDict, CorrectorDiagnostics]:
        """Recompute ``relative_humidity_<k>`` from corrected specific total
        water, temperature and surface pressure, at each level where the
        corrector modified any of them.

        Levels the corrector left untouched keep the network's relative
        humidity exactly (no round trip through q_sat). For written-back
        levels the corrector diagnostics gain
        ``delta[relative_humidity_<k>] = written_back - pre_corrector``, so
        every reported delta stays ``returned output - network output``.

        Args:
            corrected: The corrector's output.
            pre_corrector: The output passed into the corrector.
            diagnostics: The corrector's diagnostics.

        Returns:
            The output with relative humidity written back, and the updated
            diagnostics.

        Raises:
            ValueError: If the corrector modified ``relative_humidity_<k>``
                directly; the derived specific total water would then no
                longer match it, so corrections must target
                ``specific_total_water_<k>`` instead.
        """
        modified = set(diagnostics.delta)
        directly_modified = modified.intersection(
            f"{RELATIVE_HUMIDITY_PREFIX}{k}" for k in self.levels
        )
        if directly_modified:
            raise ValueError(
                "The corrector modified relative humidity at levels derived by "
                f"derived_outputs.q_from_rh: {sorted(directly_modified)}. Correct "
                "the derived specific_total_water_<k> instead."
            )
        levels = [
            k
            for k in self.levels
            if modified.intersection(
                (f"{TOTAL_WATER_PREFIX}{k}", *self._source_names(k))
            )
        ]
        if len(levels) == 0:
            return dict(corrected), diagnostics
        layer_pressure = layer_mean_pressure(
            self._vertical_coordinate, corrected[SURFACE_PRESSURE_NAME]
        )
        output = dict(corrected)
        delta = dict(diagnostics.delta)
        for k in levels:
            rh_name = f"{RELATIVE_HUMIDITY_PREFIX}{k}"
            output[rh_name] = relative_humidity_from_specific_total_water(
                corrected[f"{TOTAL_WATER_PREFIX}{k}"],
                corrected[f"{TEMPERATURE_PREFIX}{k}"],
                layer_pressure[..., k],
            )
            delta[rh_name] = output[rh_name] - pre_corrector[rh_name]
        return output, CorrectorDiagnostics(delta=delta)


@dataclasses.dataclass
class DerivedOutputsConfig:
    """
    Diagnostic outputs derived deterministically from the network's outputs
    within each step, before the corrector runs.

    Parameters:
        q_from_rh: Derive specific total water from prognostic relative
            humidity at the given levels.
    """

    q_from_rh: QFromRelativeHumidityConfig | None = None

    @property
    def derived_names(self) -> list[str]:
        """Names of the derived diagnostic outputs."""
        if self.q_from_rh is None:
            return []
        return self.q_from_rh.derived_names

    def validate_names(self, in_names: Collection[str], out_names: Collection[str]):
        if self.q_from_rh is not None:
            self.q_from_rh.validate_names(in_names, out_names)

    def build_q_from_rh(
        self, dataset_info: DatasetInfo
    ) -> QFromRelativeHumidity | None:
        if self.q_from_rh is None:
            return None
        try:
            vertical_coordinate = dataset_info.vertical_coordinate
        except MissingDatasetInfo:
            raise ValueError(
                "derived_outputs.q_from_rh requires the dataset's vertical "
                "coordinate, which is missing from the dataset info."
            )
        return self.q_from_rh.build(vertical_coordinate)
