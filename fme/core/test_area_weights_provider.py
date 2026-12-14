import copy
import logging
import pickle

import pytest
import torch

from fme.core.area_weights_provider import (
    PER_CELL_AREA_NAMES,
    AreaWeightsProviderABC,
    CosLatAreaWeightsProvider,
    OceanAreaWeightsProvider,
    area_weighting_label,
    checkpoint_null_reason,
    is_per_cell_area,
    log_area_weighting,
    store_null_reason,
)
from fme.core.constants import SPHERE_AREA_M2
from fme.core.coordinates import HEALPixCoordinates, LatLonCoordinates
from fme.core.device import get_device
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


def _weights(provider: AreaWeightsProviderABC, name: str | None) -> torch.Tensor:
    weights = provider.get_area_weights(name)
    assert weights is not None
    return weights


def _weighted_mean(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """sum_J(w_J x_J) / sum_J(w_J), independent of fme."""
    return (w * x.nan_to_num()).sum(dim=(-2, -1)) / w.sum()


@pytest.mark.parametrize("name", sorted(PER_CELL_AREA_NAMES))
def test_list_names_are_per_cell_area(name):
    assert is_per_cell_area(name)


@pytest.mark.parametrize(
    "name, expected",
    [
        ("interval_average_sea_ice_fraction", True),
        ("interval_average_sea_ice_fraction_6h", True),
        ("ocean_heat_content", False),
        ("sst", False),
        (None, False),
    ],
)
def test_is_per_cell_area(name, expected):
    assert is_per_cell_area(name) == expected


def test_get_area_weights_per_name():
    areacello, s = _statics()
    provider = OceanAreaWeightsProvider(areacello, s)
    wet = (s > 0).double()
    torch.testing.assert_close(
        _weights(provider, PER_CELL_NAME) * SPHERE_AREA_M2, areacello * wet
    )
    for name in [OCEAN_NAME, None]:
        torch.testing.assert_close(
            _weights(provider, name) * SPHERE_AREA_M2, areacello * s
        )
    assert (_weights(provider, PER_CELL_NAME)[s == 0] == 0).all()
    assert CosLatAreaWeightsProvider.get_area_weights(PER_CELL_NAME) is None


@pytest.mark.parametrize(
    "areacello, sea_surface_fraction",
    [
        (torch.tensor([[float("nan")]]), torch.tensor([[1.0]])),
        (torch.ones(NLAT, NLON), torch.ones(NLAT, NLON + 1)),
    ],
)
def test_provider_rejects_invalid_statics(areacello, sea_surface_fraction):
    with pytest.raises(ValueError):
        OceanAreaWeightsProvider(areacello, sea_surface_fraction)


def test_mean_times_area_is_total():
    areacello, s = _statics()
    wet = (s > 0).double()
    masks = SpatialMaskProvider({"mask_2d": wet})
    ops = _coordinates().get_gridded_operations(
        spatial_mask_provider=masks, area_weights_provider=_provider()
    )
    torch.manual_seed(1)
    x = torch.randn(3, NLAT, NLON, dtype=torch.float64) * wet
    for name, cell_fraction in [(PER_CELL_NAME, wet), (OCEAN_NAME, s)]:
        total = (areacello * cell_fraction * x).sum(dim=(-2, -1))
        torch.testing.assert_close(
            ops.area_weighted_mean(x, name=name) * ops.reduction_area_m2(name),
            total,
        )
        torch.testing.assert_close(
            ops.area_weighted_sum(x, name=name) * SPHERE_AREA_M2, total
        )


def test_per_cell_name_excludes_land_without_mask():
    areacello, s = _statics()
    ops = _coordinates().get_gridded_operations(
        spatial_mask_provider=NullSpatialMaskProvider,
        area_weights_provider=_provider(),
    )
    x = torch.ones(NLAT, NLON, dtype=torch.float64)
    x[s == 0] = float("nan")
    torch.testing.assert_close(
        ops.area_weighted_mean(x, name=PER_CELL_NAME),
        torch.tensor(1.0, dtype=torch.float64),
    )
    torch.testing.assert_close(
        ops.reduction_area_m2(PER_CELL_NAME), float((areacello * (s > 0)).sum())
    )


def test_level_mask_applies_to_ocean_name():
    areacello, s = _statics()
    mask_2d = (s > 0).double()
    mask_1 = mask_2d.clone()
    mask_1[2, :3] = 0.0
    masks = SpatialMaskProvider({"mask_2d": mask_2d, "mask_1": mask_1})
    ops = _coordinates().get_gridded_operations(
        spatial_mask_provider=masks, area_weights_provider=_provider()
    )
    torch.manual_seed(1)
    x = torch.randn(3, NLAT, NLON, dtype=torch.float64)
    x_masked = x.where(mask_1 > 0, float("nan"))
    torch.testing.assert_close(
        ops.area_weighted_mean(x_masked, name="thetao_1"),
        _weighted_mean(x_masked, areacello * s * mask_1),
    )


def test_rmse_squared_is_bias_squared_plus_std_squared_for_per_cell_name():
    areacello, s = _statics()
    wet = (s > 0).double()
    ops = _coordinates().get_gridded_operations(
        spatial_mask_provider=SpatialMaskProvider({"mask_2d": wet}),
        area_weights_provider=_provider(),
    )
    torch.manual_seed(2)
    truth = torch.randn(2, NLAT, NLON, dtype=torch.float64)
    predicted = truth + 0.3 + 0.1 * torch.randn(2, NLAT, NLON, dtype=torch.float64)
    error = predicted - truth
    bias = ops.area_weighted_mean(error, name=PER_CELL_NAME)
    mse = ops.area_weighted_mean(error**2, name=PER_CELL_NAME)
    variance = ops.area_weighted_mean(
        (error - bias[:, None, None]) ** 2, name=PER_CELL_NAME
    )
    torch.testing.assert_close(mse, bias**2 + variance)


def test_null_provider_keeps_latitude_weights():
    coordinates = _coordinates()
    x = torch.randn(2, NLAT, NLON)
    without = coordinates.get_gridded_operations()
    with_null = coordinates.get_gridded_operations(
        area_weights_provider=CosLatAreaWeightsProvider
    )
    torch.testing.assert_close(
        with_null.area_weighted_mean(x, name=PER_CELL_NAME),
        without.area_weighted_mean(x),
    )
    with_provider = coordinates.get_gridded_operations(
        area_weights_provider=_provider()
    )
    assert not torch.allclose(
        with_provider.area_weighted_mean(x.double()),
        without.area_weighted_mean(x).double(),
    )


@pytest.mark.parametrize(
    "copy_provider",
    [copy.deepcopy, lambda provider: pickle.loads(pickle.dumps(provider))],
    ids=["deepcopy", "pickle"],
)
def test_copied_cos_lat_provider_keeps_latitude_weights(copy_provider):
    provider = copy_provider(CosLatAreaWeightsProvider)
    assert provider is not CosLatAreaWeightsProvider
    assert provider.get_area_weights(OCEAN_NAME) is None
    assert area_weighting_label(provider) == "cos_lat"
    p = _provider()
    assert p.merge(provider) is p
    assert provider.merge(p) is p
    coordinates = _coordinates()
    x = torch.randn(2, NLAT, NLON)
    torch.testing.assert_close(
        coordinates.get_gridded_operations(
            area_weights_provider=provider
        ).area_weighted_mean(x, name=PER_CELL_NAME),
        coordinates.get_gridded_operations().area_weighted_mean(x),
    )


def test_provider_shape_must_match_grid():
    provider = OceanAreaWeightsProvider(
        torch.ones(NLAT + 1, NLON), torch.ones(NLAT + 1, NLON)
    )
    with pytest.raises(ValueError, match="shape"):
        _coordinates().get_gridded_operations(area_weights_provider=provider)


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


def test_equality_compares_both_statics():
    areacello, s = _statics()
    p = OceanAreaWeightsProvider(areacello, s)
    assert p == OceanAreaWeightsProvider(areacello.clone(), s.clone())
    s_other = s.clone()
    s_other[0, 0] = 0.5
    assert p != OceanAreaWeightsProvider(areacello, s_other)


def test_merge():
    areacello, s = _statics()
    p = _provider()
    q = OceanAreaWeightsProvider(2 * areacello, s)
    assert CosLatAreaWeightsProvider.merge(CosLatAreaWeightsProvider) is (
        CosLatAreaWeightsProvider
    )
    assert CosLatAreaWeightsProvider.merge(p) is p
    assert p.merge(CosLatAreaWeightsProvider) is p
    assert p.merge(_provider()) is p
    with pytest.raises(ValueError, match="different area weights"):
        p.merge(q)


def test_state_round_trip():
    p = _provider()
    state = p.get_state()
    assert set(state) == {"areacello", "sea_surface_fraction"}
    reloaded = OceanAreaWeightsProvider.from_state(state)
    assert reloaded == p
    assert _weights(reloaded, OCEAN_NAME).device == get_device()


def test_area_weights_state_restores_one_weight_for_every_name():
    areacello, s = _statics()
    weights = areacello * s / SPHERE_AREA_M2
    provider = OceanAreaWeightsProvider.from_state({"area_weights": weights})
    for name in [PER_CELL_NAME, OCEAN_NAME, None]:
        torch.testing.assert_close(_weights(provider, name).cpu(), weights)


def test_area_weighting_label():
    assert area_weighting_label(CosLatAreaWeightsProvider) == "cos_lat"
    assert area_weighting_label(_provider()) == "per_name"


_PER_NAME = (
    "area_weighting=per_name, areacello x sea_surface_fraction; per-cell-area "
    "names areacello x 1[sea_surface_fraction > 0]."
)


@pytest.mark.parametrize(
    "kind, null_reason, source, realm, expected",
    [
        (
            "per_name",
            None,
            "training dataset",
            "ocean",
            f"Area weights (ocean, from training dataset): {_PER_NAME}",
        ),
        (
            "per_name",
            None,
            "checkpoint",
            None,
            f"Area weights (from checkpoint): {_PER_NAME}",
        ),
        (
            "null",
            store_null_reason(("areacello",)),
            "training dataset",
            "ocean",
            "Area weights (ocean, from training dataset): area_weighting=cos_lat, "
            "cos(lat), because the dataset lacks areacello.",
        ),
        (
            "null",
            store_null_reason(("sea_surface_fraction",)),
            "training dataset",
            "ocean",
            "Area weights (ocean, from training dataset): area_weighting=cos_lat, "
            "cos(lat), because the dataset lacks sea_surface_fraction.",
        ),
        (
            "null",
            store_null_reason(("areacello", "sea_surface_fraction")),
            "training dataset",
            "atmosphere",
            "Area weights (atmosphere, from training dataset): "
            "area_weighting=cos_lat, cos(lat), because the dataset lacks "
            "areacello and sea_surface_fraction.",
        ),
        (
            "null",
            store_null_reason(()),
            "training dataset",
            "ocean",
            "Area weights (ocean, from training dataset): area_weighting=cos_lat, "
            "cos(lat), because areacello and sea_surface_fraction are in "
            "different merged source datasets.",
        ),
        (
            "null",
            checkpoint_null_reason({}),
            "checkpoint",
            "ocean",
            "Area weights (ocean, from checkpoint): area_weighting=cos_lat, "
            "cos(lat), because the checkpoint has no area_weights_provider.",
        ),
        (
            "null",
            checkpoint_null_reason({"area_weights_provider": None}),
            "checkpoint",
            "ocean",
            "Area weights (ocean, from checkpoint): area_weighting=cos_lat, "
            "cos(lat), because the checkpoint's area_weights_provider is None.",
        ),
        (
            "null",
            None,
            "checkpoint",
            None,
            "Area weights (from checkpoint): area_weighting=cos_lat, cos(lat), "
            "because no area weights were given.",
        ),
    ],
)
def test_log_area_weighting(caplog, kind, null_reason, source, realm, expected):
    areacello, s = _statics()
    provider: AreaWeightsProviderABC = {
        "per_name": OceanAreaWeightsProvider(areacello, s),
        "null": CosLatAreaWeightsProvider,
    }[kind]
    with caplog.at_level(logging.INFO):
        log_area_weighting(provider, null_reason, source, realm)
    assert [(r.levelno, r.getMessage()) for r in caplog.records] == [
        (logging.INFO, expected)
    ]
