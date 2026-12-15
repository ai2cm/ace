import copy
import logging
import pickle

import pytest
import torch

from fme.core.area_weights_provider import (
    STORE_LACKS_AREA_WEIGHTS,
    CosLatAreaWeightsProvider,
    OceanAreaWeightsProvider,
    is_per_cell_area,
    warn_if_store_lacks_area_weights,
)
from fme.core.constants import SPHERE_AREA_M2
from fme.core.coordinates import HEALPixCoordinates, LatLonCoordinates
from fme.core.spatial_mask_provider import NullSpatialMaskProvider, SpatialMaskProvider

NLAT, NLON = 4, 8
PER_CELL_NAME = "hfds_total_area"
OCEAN_NAME = "sst"


def _coordinates() -> LatLonCoordinates:
    return LatLonCoordinates(
        lat=torch.linspace(-67.5, 67.5, NLAT), lon=torch.arange(NLON) * 45.0
    )


def _statics() -> tuple[torch.Tensor, torch.Tensor]:
    """float64 areacello (m2), finite everywhere, and sea_surface_fraction,
    with land, partial and full ocean cells."""
    torch.manual_seed(0)
    areacello = 1e12 * (1.0 + torch.rand(NLAT, NLON, dtype=torch.float64))
    sea_surface_fraction = torch.rand(NLAT, NLON, dtype=torch.float64)
    sea_surface_fraction[0, :] = 1.0
    sea_surface_fraction[1, 2] = 0.0
    sea_surface_fraction[3, :2] = 0.0
    return areacello, sea_surface_fraction


def _provider() -> OceanAreaWeightsProvider:
    return OceanAreaWeightsProvider(*_statics())


@pytest.mark.parametrize(
    "name, expected",
    [("interval_average_sea_ice_fraction_6h", True), ("sst", False)],
)
def test_is_per_cell_area(name, expected):
    assert is_per_cell_area(name) == expected


def test_mean_times_area_is_total():
    areacello, s = _statics()
    wet = (s > 0).double()
    mask_1 = wet.clone()
    mask_1[2, :3] = 0.0
    masks = SpatialMaskProvider({"mask_2d": wet, "mask_1": mask_1})
    torch.manual_seed(1)
    x = torch.randn(3, NLAT, NLON, dtype=torch.float64)
    for mask_provider, name, weight in [
        (masks, PER_CELL_NAME, areacello * wet),
        (masks, OCEAN_NAME, areacello * s),
        (masks, "thetao_1", areacello * s * mask_1),
        (NullSpatialMaskProvider, PER_CELL_NAME, areacello * wet),
    ]:
        ops = _coordinates().get_gridded_operations(
            spatial_mask_provider=mask_provider, area_weights_provider=_provider()
        )
        total = (weight * x).sum(dim=(-2, -1))
        torch.testing.assert_close(
            ops.area_weighted_mean(x, name=name) * ops.reduction_area_m2(name),
            total,
        )
        torch.testing.assert_close(
            ops.area_weighted_sum(x, name=name) * SPHERE_AREA_M2, total
        )


@pytest.mark.parametrize(
    "copy_provider",
    [copy.deepcopy, lambda provider: pickle.loads(pickle.dumps(provider))],
    ids=["deepcopy", "pickle"],
)
def test_copied_cos_lat_provider_keeps_latitude_weights(copy_provider):
    provider = copy_provider(CosLatAreaWeightsProvider)
    assert provider == CosLatAreaWeightsProvider
    coordinates = _coordinates()
    x = torch.randn(2, NLAT, NLON)
    torch.testing.assert_close(
        coordinates.get_gridded_operations(
            area_weights_provider=provider
        ).area_weighted_mean(x, name=PER_CELL_NAME),
        coordinates.get_gridded_operations().area_weighted_mean(x),
    )


def test_healpix_rejects_provider():
    coordinates = HEALPixCoordinates(
        face=torch.arange(12), width=torch.arange(2), height=torch.arange(2)
    )
    provider = OceanAreaWeightsProvider(
        torch.ones(coordinates.shape, dtype=torch.float64),
        torch.ones(coordinates.shape, dtype=torch.float64),
    )
    with pytest.raises(NotImplementedError):
        coordinates.get_gridded_operations(area_weights_provider=provider)


def test_area_weights_state_restores_one_weight_for_every_name():
    areacello, s = _statics()
    weights = areacello * s / SPHERE_AREA_M2
    provider = OceanAreaWeightsProvider.from_state({"area_weights": weights})
    for name in [PER_CELL_NAME, OCEAN_NAME, None]:
        torch.testing.assert_close(
            provider.weights_by_key()[provider.weight_key(name)].cpu(), weights
        )


@pytest.mark.parametrize(
    "checkpoint_has_weights, store_has_weights",
    [(True, False), (True, True), (False, True), (False, False)],
)
def test_warn_if_store_lacks_area_weights(
    caplog, checkpoint_has_weights, store_has_weights
):
    def provider(has_weights: bool):
        return _provider() if has_weights else CosLatAreaWeightsProvider

    with caplog.at_level(logging.WARNING):
        warn_if_store_lacks_area_weights(
            provider(checkpoint_has_weights), provider(store_has_weights)
        )
    warns = checkpoint_has_weights and not store_has_weights
    expected = [STORE_LACKS_AREA_WEIGHTS] if warns else []
    assert [r.getMessage() for r in caplog.records] == expected
