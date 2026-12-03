import dataclasses
import os
from unittest.mock import MagicMock

import pytest
import torch
import xarray as xr

import fme.downscaling.models
from fme.core.coordinates import LatLonCoordinates
from fme.core.device import get_device
from fme.core.loss import LossConfig
from fme.core.normalizer import NormalizationConfig
from fme.core.optimization import OptimizationConfig
from fme.downscaling.data import (
    BatchData,
    BatchedLatLonCoordinates,
    PairedBatchData,
    StaticInput,
    StaticInputs,
)
from fme.downscaling.metrics_and_maths import interpolate
from fme.downscaling.models import (
    CheckpointModelConfig,
    DiffusionModel,
    DiffusionModelConfig,
    PairedNormalizationConfig,
    UpsamplingConfig,
    _build_variable_loss_weight_tensor,
    _repeat_batch_by_samples,
    _separate_interleaved_samples,
)
from fme.downscaling.modules.diffusion_registry import DiffusionModuleRegistrySelector
from fme.downscaling.noise import LogNormalNoiseDistribution
from fme.downscaling.test_utils import cell_centered_coordinate
from fme.downscaling.typing_ import FineResCoarseResPair


class LinearDownscaling(torch.nn.Module):
    def __init__(
        self,
        factor: int,
        fine_img_shape: tuple[int, int],
        n_channels_in: int = 1,
        n_channels_out: int | None = None,
    ):
        super().__init__()
        self.img_shape = fine_img_shape
        self.n_channels_in = n_channels_in
        self.n_channels_out = n_channels_out or n_channels_in
        height, width = fine_img_shape
        self.linear = torch.nn.Linear(
            ((height * width) // factor**2) * n_channels_in,
            height * width * self.n_channels_out,
            bias=False,
        )
        self._coarse_img_shape = (height // factor, width // factor)

    def forward(self, x):
        x = self.linear(torch.flatten(x, start_dim=1))
        x = x.view(x.shape[0], self.n_channels_out, *self.img_shape)
        return x


class DummyModule(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return x


# returns paired batch data mock
def get_mock_batch(shape, topography_scale_factor: int = 1):
    batch = MagicMock()
    batch.data = {"x": torch.ones(*shape, device=get_device())}
    return batch


def get_mock_paired_batch(coarse_shape, fine_shape):
    coarse = get_mock_batch(coarse_shape)
    fine = get_mock_batch(fine_shape)

    return FineResCoarseResPair(fine=fine, coarse=coarse)


def make_batch_data(
    shape: tuple[int, int, int],
    lat_values: list[float],
    lon_values: list[float],
) -> BatchData:
    """Create a BatchData with proper monotonic coordinates."""
    batch_size, lat_size, lon_size = shape
    assert lat_size == len(lat_values)
    assert lon_size == len(lon_values)
    data = {"x": torch.ones(batch_size, lat_size, lon_size, device=get_device())}
    time = xr.DataArray(range(batch_size), dims=["batch"])
    lat = torch.tensor(lat_values, dtype=torch.float32)
    lon = torch.tensor(lon_values, dtype=torch.float32)
    latlon = BatchedLatLonCoordinates(
        lat=lat.unsqueeze(0).expand(batch_size, -1),
        lon=lon.unsqueeze(0).expand(batch_size, -1),
    )
    return BatchData(data=data, time=time, latlon_coordinates=latlon)


def make_paired_batch_data(
    coarse_shape: tuple[int, int],
    fine_shape: tuple[int, int],
    batch_size: int = 2,
) -> PairedBatchData:
    """
    Create a PairedBatchData with consistent monotonic coordinates.
    """
    lat_c, lon_c = coarse_shape
    lat_f, lon_f = fine_shape
    fine_lat = cell_centered_coordinate(0.0, lat_f, n=lat_f)
    fine_lon = cell_centered_coordinate(0.0, lon_f, n=lon_f)
    coarse_lat = cell_centered_coordinate(0.0, lat_f, n=lat_c)
    coarse_lon = cell_centered_coordinate(0.0, lon_f, n=lon_c)
    fine = make_batch_data((batch_size, lat_f, lon_f), fine_lat, fine_lon)
    coarse = make_batch_data((batch_size, lat_c, lon_c), coarse_lat, coarse_lon)
    return PairedBatchData(fine=fine, coarse=coarse)


def make_fine_coords(fine_shape: tuple[int, int]) -> LatLonCoordinates:
    """Create LatLonCoordinates with proper monotonic coordinates for given shape."""
    lat_size, lon_size = fine_shape
    return LatLonCoordinates(
        lat=cell_centered_coordinate(0.0, lat_size, n=lat_size),
        lon=cell_centered_coordinate(0.0, lon_size, n=lon_size),
    )


def make_static_inputs(fine_shape: tuple[int, int]) -> StaticInputs:
    """Create StaticInputs with proper monotonic coordinates for given shape."""
    coords = make_fine_coords(fine_shape)
    return StaticInputs(
        fields=[StaticInput(torch.ones(*fine_shape, device=get_device()))],
        coords=coords,
    )


def test_module_serialization(tmp_path):
    coarse_shape = (8, 16)
    fine_shape = (16, 32)
    static_inputs = make_static_inputs(fine_shape)
    fine_coords = static_inputs.coords
    model = _get_diffusion_model(
        full_fine_coords=fine_coords,
        coarse_shape=coarse_shape,
        downscale_factor=2,
        predict_residual=True,
        use_fine_topography=False,
        static_inputs=static_inputs,
    )
    model_from_state = DiffusionModel.from_state(model.get_state())
    assert all(
        torch.equal(p1, p2)
        for p1, p2 in zip(
            model.module.parameters(), model_from_state.module.parameters()
        )
    )
    assert model_from_state.full_fine_coords is not None
    assert torch.equal(
        model_from_state.full_fine_coords.lat.cpu(), fine_coords.lat.cpu()
    )
    assert torch.equal(
        model_from_state.full_fine_coords.lon.cpu(), fine_coords.lon.cpu()
    )

    torch.save(model.get_state(), tmp_path / "test.ckpt")
    model_from_disk = DiffusionModel.from_state(
        torch.load(tmp_path / "test.ckpt", map_location="cpu", weights_only=False),
    )
    assert all(
        torch.equal(p1, p2)
        for p1, p2 in zip(
            model.module.parameters(), model_from_disk.module.parameters()
        )
    )
    loaded_static_inputs = model_from_disk.static_inputs
    assert loaded_static_inputs is not None
    assert torch.equal(
        loaded_static_inputs.fields[0].data, static_inputs.fields[0].data
    )
    assert model_from_disk.full_fine_coords is not None
    assert torch.equal(
        model_from_disk.full_fine_coords.lat.cpu(), fine_coords.lat.cpu()
    )
    assert torch.equal(
        model_from_disk.full_fine_coords.lon.cpu(), fine_coords.lon.cpu()
    )


def test_model_raises_when_no_static_fields_but_topography_required():
    coarse_shape = (8, 16)
    fine_shape = (16, 32)
    fine_coords = make_fine_coords(fine_shape)
    with pytest.raises(ValueError):
        _get_diffusion_model(
            coarse_shape=coarse_shape,
            downscale_factor=2,
            full_fine_coords=fine_coords,
            use_fine_topography=True,
            static_inputs=StaticInputs(fields=[], coords=fine_coords),
        )


def _get_diffusion_model(
    coarse_shape,
    downscale_factor,
    full_fine_coords: LatLonCoordinates,
    predict_residual=True,
    use_fine_topography=True,
    static_inputs: StaticInputs | None = None,
    upsampling: UpsamplingConfig | None = None,
    module: DiffusionModuleRegistrySelector | None = None,
):
    normalizer = PairedNormalizationConfig(
        NormalizationConfig(means={"x": 0.0}, stds={"x": 1.0}),
        NormalizationConfig(means={"x": 0.0}, stds={"x": 1.0}),
    )
    return DiffusionModelConfig(
        module=module
        or DiffusionModuleRegistrySelector(
            "unet_diffusion_song", {"model_channels": 4}
        ),
        loss=LossConfig(type="MSE"),
        in_names=["x"],
        out_names=["x"],
        normalization=normalizer,
        p_mean=-1.0,
        p_std=1.0,
        sigma_min=0.1,
        sigma_max=1.0,
        churn=0.5,
        num_diffusion_generation_steps=3,
        predict_residual=predict_residual,
        use_fine_topography=use_fine_topography,
        upsampling=upsampling or UpsamplingConfig(),
    ).build(
        coarse_shape,
        downscale_factor,
        full_fine_coords=full_fine_coords,
        static_inputs=static_inputs,
    )


@pytest.mark.parametrize("predict_residual", [True, False])
@pytest.mark.parametrize("use_fine_topography", [True, False])
def test_diffusion_model_train_and_generate(predict_residual, use_fine_topography):
    coarse_shape = (8, 16)
    fine_shape = (16, 32)
    batch_size = 2
    fine_coords = make_fine_coords(fine_shape)
    if use_fine_topography:
        static_inputs = make_static_inputs(fine_shape)
        batch = make_paired_batch_data(coarse_shape, fine_shape, batch_size)
    else:
        static_inputs = StaticInputs(fields=[], coords=fine_coords)
        batch = make_paired_batch_data(coarse_shape, fine_shape, batch_size)
    model = _get_diffusion_model(
        full_fine_coords=fine_coords,
        coarse_shape=coarse_shape,
        downscale_factor=2,
        predict_residual=predict_residual,
        use_fine_topography=use_fine_topography,
        static_inputs=static_inputs,
    )

    assert model._get_fine_shape(coarse_shape) == fine_shape

    optimization = OptimizationConfig().build(modules=[model.module], max_epochs=2)
    train_outputs = model.train_on_batch(batch, optimization)
    assert torch.allclose(train_outputs.target["x"], batch.fine.data["x"])

    n_generated_samples = 2
    generated_outputs = [
        model.generate_on_batch(batch) for _ in range(n_generated_samples)
    ]

    for generated_output in generated_outputs:
        assert (
            generated_output.prediction["x"].shape == generated_output.target["x"].shape
        )

    assert torch.all(
        generated_outputs[0].prediction["x"] != generated_outputs[1].prediction["x"]
    )


def test_interleaved_samples_round_trip():
    batch_size = 2
    n_samples = 3

    batch = torch.concat([torch.ones(1, 5), torch.ones(1, 5) * 2], dim=0)
    with_combined_samples = _repeat_batch_by_samples(batch, n_samples)
    with_batch_sample_dims = _separate_interleaved_samples(
        with_combined_samples, n_samples
    )
    assert with_batch_sample_dims.shape == (batch_size, n_samples, 5)
    assert torch.equal(batch, with_batch_sample_dims[:, 0])


def test_normalizer_serialization(tmp_path):
    coarse_shape = (8, 16)

    means = xr.Dataset({"x": 0.0})
    stds = xr.Dataset({"x": 1.0})
    means.to_netcdf(tmp_path / "means.nc")
    stds.to_netcdf(tmp_path / "stds.nc")
    fine_shape = (coarse_shape[0] * 2, coarse_shape[1] * 2)
    model = _get_diffusion_model(
        coarse_shape=coarse_shape,
        downscale_factor=2,
        full_fine_coords=make_fine_coords(fine_shape),
        predict_residual=False,
        use_fine_topography=False,
    )
    torch.save(model.get_state(), tmp_path / "test.ckpt")

    # normalization should be loaded into model config when get_state called,
    # delete netcdfs to check that data is dumped and loaded with checkpoint
    os.remove(tmp_path / "means.nc")
    os.remove(tmp_path / "stds.nc")

    model_from_disk = DiffusionModel.from_state(
        torch.load(tmp_path / "test.ckpt", map_location="cpu", weights_only=False),
    )

    assert model_from_disk.normalizer.fine.means == {"x": 0}
    assert model_from_disk.normalizer.fine.stds == {"x": 1}
    assert model_from_disk.normalizer.coarse.means == {"x": 0}
    assert model_from_disk.normalizer.coarse.stds == {"x": 1}


def test_use_fine_topography_raises_when_module_does_not_use_interpolated_input():
    normalization_config = PairedNormalizationConfig(
        NormalizationConfig(means={"x": 0.0}, stds={"x": 1.0}),
        NormalizationConfig(means={"x": 0.0}, stds={"x": 1.0}),
    )
    invalid_selector = DiffusionModuleRegistrySelector(
        "prebuilt",
        {"module": None},
        expects_interpolated_input=False,
    )
    with pytest.raises(ValueError):
        DiffusionModelConfig(  # type: ignore
            invalid_selector,  # type: ignore
            LossConfig(type="MSE"),
            ["x"],
            ["x"],
            normalization_config,
            use_fine_topography=True,
            p_mean=-1.0,
            p_std=1.0,
            sigma_min=0.1,
            sigma_max=1.0,
            churn=0.5,
            num_diffusion_generation_steps=3,
            predict_residual=True,
        )


def test_DiffusionModel_generate_on_batch_no_target():
    fine_shape = (32, 32)
    coarse_shape = (16, 16)
    downscale_factor = 2
    static_inputs = make_static_inputs(fine_shape)
    model = _get_diffusion_model(
        coarse_shape=coarse_shape,
        downscale_factor=downscale_factor,
        full_fine_coords=static_inputs.coords,
        predict_residual=True,
        use_fine_topography=True,
        static_inputs=static_inputs,
    )

    batch_size = 2
    n_generated_samples = 2

    coarse_lat = cell_centered_coordinate(0.0, fine_shape[0], n=coarse_shape[0])
    coarse_lon = cell_centered_coordinate(0.0, fine_shape[1], n=coarse_shape[1])
    coarse_batch = make_batch_data((batch_size, *coarse_shape), coarse_lat, coarse_lon)

    samples = model.generate_on_batch_no_target(
        coarse_batch,
        n_samples=n_generated_samples,
    )

    assert samples["x"].shape == (
        batch_size,
        n_generated_samples,
        *fine_shape,
    )


def test_DiffusionModel_generate_on_batch_no_target_arbitrary_input_size():
    # The model subsets its own stored static_inputs based on coarse batch
    # coordinates. The stored static_inputs must cover the full fine domain
    # for all tested batch sizes.
    coarse_shape = (16, 16)
    downscale_factor = 2
    # Full fine domain: 64x64 covers inputs for both (8,8) and (32,32) coarse inputs
    # with a downscaling factor of 2
    full_fine_size = 64
    full_fine_shape = (full_fine_size, full_fine_size)
    static_inputs = make_static_inputs(full_fine_shape)
    # need to build with static inputs to get the correct n_in_channels
    model = _get_diffusion_model(
        coarse_shape=coarse_shape,
        downscale_factor=downscale_factor,
        full_fine_coords=static_inputs.coords,
        predict_residual=True,
        use_fine_topography=True,
        static_inputs=static_inputs,
    )
    n_ensemble = 2
    batch_size = 2

    for alternative_input_shape in [(8, 8), (32, 32)]:
        fine_shape = tuple(dim * downscale_factor for dim in alternative_input_shape)
        alt_y, alt_x = alternative_input_shape
        coarse_lat = cell_centered_coordinate(0.0, alt_y * downscale_factor, n=alt_y)
        coarse_lon = cell_centered_coordinate(0.0, alt_x * downscale_factor, n=alt_x)
        coarse_batch = make_batch_data(
            (batch_size, *alternative_input_shape), coarse_lat, coarse_lon
        )
        samples = model.generate_on_batch_no_target(coarse_batch, n_samples=n_ensemble)

        assert samples["x"].shape == (
            batch_size,
            n_ensemble,
            *fine_shape,
        )


def test_lognorm_noise_backwards_compatibility():
    normalizer = PairedNormalizationConfig(
        NormalizationConfig(means={"x": 0.0}, stds={"x": 1.0}),
        NormalizationConfig(means={"x": 0.0}, stds={"x": 1.0}),
    )

    model_config = DiffusionModelConfig(
        module=DiffusionModuleRegistrySelector(
            "unet_diffusion_song", {"model_channels": 4}
        ),
        loss=LossConfig(type="MSE"),
        in_names=["x"],
        out_names=["x"],
        normalization=normalizer,
        p_mean=-1.0,
        p_std=1.0,
        sigma_min=0.1,
        sigma_max=1.0,
        churn=0.5,
        num_diffusion_generation_steps=3,
        training_noise_distribution=None,
        use_fine_topography=False,
        predict_residual=True,
    )
    assert model_config.noise_distribution == LogNormalNoiseDistribution(
        p_mean=-1.0, p_std=1.0
    )
    model = model_config.build(
        (32, 32),
        2,
        full_fine_coords=make_fine_coords((64, 64)),
        static_inputs=StaticInputs(fields=[], coords=make_fine_coords((64, 64))),
    )
    state = model.get_state()

    # test from_state on checkpoints saved prior to noise distribution classes
    del state["config"]["training_noise_distribution"]
    model_from_state = DiffusionModel.from_state(state)
    assert model_from_state.config.noise_distribution == LogNormalNoiseDistribution(
        p_mean=-1.0, p_std=1.0
    )


def test_noise_config_error():
    normalizer = PairedNormalizationConfig(
        NormalizationConfig(means={"x": 0.0}, stds={"x": 1.0}),
        NormalizationConfig(means={"x": 0.0}, stds={"x": 1.0}),
    )

    with pytest.raises(ValueError):
        DiffusionModelConfig(
            module=DiffusionModuleRegistrySelector(
                "unet_diffusion_song", {"model_channels": 4}
            ),
            loss=LossConfig(type="MSE"),
            in_names=["x"],
            out_names=["x"],
            normalization=normalizer,
            p_mean=-1.0,
            p_std=1.0,
            sigma_min=0.1,
            sigma_max=1.0,
            churn=0.5,
            num_diffusion_generation_steps=3,
            training_noise_distribution=LogNormalNoiseDistribution(-1.0, 1.0),
            use_fine_topography=False,
            predict_residual=True,
        )


def test_get_fine_coords_for_batch():
    # Model trained on full coarse (8x16) / fine (16x32) grid
    coarse_shape = (8, 16)
    fine_shape = (16, 32)
    downscale_factor = 2
    static_inputs = make_static_inputs(fine_shape)
    model = _get_diffusion_model(
        coarse_shape=coarse_shape,
        downscale_factor=downscale_factor,
        full_fine_coords=static_inputs.coords,
        use_fine_topography=True,
        static_inputs=static_inputs,
    )

    # Build a batch covering a spatial patch: middle 4 coarse lats and 8 coarse lons.
    full_coarse_lat = cell_centered_coordinate(0.0, fine_shape[0], n=coarse_shape[0])
    full_coarse_lon = cell_centered_coordinate(0.0, fine_shape[1], n=coarse_shape[1])
    patch_coarse_lat = full_coarse_lat[2:6].tolist()  # [5, 7, 9, 11]
    patch_coarse_lon = full_coarse_lon[4:12].tolist()  # [9, 11, ..., 23]
    batch = make_batch_data((2, 4, 8), patch_coarse_lat, patch_coarse_lon)

    result = model.get_fine_coords_for_batch(batch)

    expected_lat = model.full_fine_coords.lat[4:12]
    expected_lon = model.full_fine_coords.lon[8:24]
    assert torch.allclose(result.lat, expected_lat)
    assert torch.allclose(result.lon, expected_lon)


def _make_global_fine_coords_and_static(fine_shape: tuple[int, int]):
    """Return a global-covering LatLonCoordinates and matching StaticInputs."""
    global_fine_lon = cell_centered_coordinate(0.0, 360.0, fine_shape[1])
    global_fine_lat = cell_centered_coordinate(0.0, fine_shape[0], n=fine_shape[0])
    full_fine_coords = LatLonCoordinates(lat=global_fine_lat, lon=global_fine_lon)
    static_field = torch.arange(
        fine_shape[0] * fine_shape[1], dtype=torch.float32
    ).reshape(*fine_shape)
    static_inputs = StaticInputs(
        fields=[StaticInput(static_field)], coords=full_fine_coords
    )
    return full_fine_coords, static_inputs


def test_with_rolled_lon_no_roll_returns_same():
    """with_rolled_lon returns the original model when no roll is needed."""
    coarse_shape = (8, 16)
    fine_shape = (16, 32)
    static_inputs = make_static_inputs(fine_shape)
    model = _get_diffusion_model(
        coarse_shape=coarse_shape,
        downscale_factor=2,
        full_fine_coords=static_inputs.coords,
        static_inputs=static_inputs,
    )
    coarse_lon = cell_centered_coordinate(0.0, fine_shape[1], n=coarse_shape[1])
    assert model._is_longitude_rolled is False
    assert model.with_rolled_lon(coarse_lon) is model


def test_with_rolled_lon_shifts_coords_and_shares_weights():
    """with_rolled_lon: new model with rolled coords, shared network weights."""
    coarse_shape = (8, 16)
    fine_shape = (16, 32)
    full_fine_coords, static_inputs = _make_global_fine_coords_and_static(fine_shape)
    model = _get_diffusion_model(
        coarse_shape=coarse_shape,
        downscale_factor=2,
        full_fine_coords=full_fine_coords,
        static_inputs=static_inputs,
    )

    coarse_lon = torch.tensor([-10.0, -5.0, 0.0, 5.0], dtype=torch.float32)
    rolled = model.with_rolled_lon(coarse_lon)

    # The rolled model is flagged inference-only; the original is left unmarked.
    assert model._is_longitude_rolled is False
    assert rolled._is_longitude_rolled is True

    # Reconstruction wraps a fresh module around the SAME raw weights.
    assert rolled.module is not model.module
    assert next(rolled.module.parameters()) is next(model.module.parameters())
    assert torch.all(rolled.full_fine_coords.lon[1:] > rolled.full_fine_coords.lon[:-1])
    assert rolled.full_fine_coords.lon[0].item() < 0

    # Value-level check that coords and static data rolled together, lon-only.
    # The roll amount is recovered from the coords; the static field encodes its
    # original flat index, so a coord/data roll mismatch or an accidental lat
    # roll changes values.
    orig_lon = model.full_fine_coords.lon
    rolled_lon = rolled.full_fine_coords.lon
    roll = int(torch.argmin(torch.abs(orig_lon - rolled_lon[0] % 360.0)).item())
    assert roll > 0
    assert torch.allclose(rolled_lon % 360.0, torch.roll(orig_lon, -roll) % 360.0)
    assert model.static_inputs is not None and rolled.static_inputs is not None
    assert torch.equal(
        rolled.static_inputs.fields[0].data,
        torch.roll(model.static_inputs.fields[0].data, -roll, dims=-1),
    )

    # Guards against accidental double-rolling: the second roll resolves to 0
    # (full rotation), so the twice-rolled model has identical coords and static
    # inputs to the once-rolled one.
    twice = rolled.with_rolled_lon(coarse_lon)
    assert torch.equal(twice.full_fine_coords.lon, rolled.full_fine_coords.lon)
    assert twice.static_inputs is not None
    assert torch.equal(
        twice.static_inputs.fields[0].data, rolled.static_inputs.fields[0].data
    )


def test_train_on_batch_raises_for_rolled_model():
    """A longitude-rolled model is inference only and must reject training."""
    coarse_shape = (8, 16)
    fine_shape = (16, 32)
    batch_size = 2
    full_fine_coords, static_inputs = _make_global_fine_coords_and_static(fine_shape)
    model = _get_diffusion_model(
        coarse_shape=coarse_shape,
        downscale_factor=2,
        full_fine_coords=full_fine_coords,
        static_inputs=static_inputs,
    )

    coarse_lon = torch.tensor([-10.0, -5.0, 0.0, 5.0], dtype=torch.float32)
    rolled = model.with_rolled_lon(coarse_lon)

    batch = make_paired_batch_data(coarse_shape, fine_shape, batch_size)
    optimization = OptimizationConfig().build(modules=[rolled.module], max_epochs=2)
    with pytest.raises(RuntimeError, match="longitude-rolled"):
        rolled.train_on_batch(batch, optimization)


def test_roll_diffusion_model_keeps_fine_aligned_to_coarse_cells():
    """A seam-crossing domain must roll the fine grid by whole coarse cells.

    The roll is anchored on the western coarse-cell edge, not its center. If it
    anchored on the center it would roll an extra downscale_factor // 2 fine
    points, leaving no fine margin below the western coarse cell -- which makes
    get_fine_coords_for_batch raise -- and splitting that cell across the seam.
    """
    coarse_shape = (4, 8)
    fine_shape = (16, 32)
    factor = 4
    full_fine_coords, static_inputs = _make_global_fine_coords_and_static(fine_shape)
    model = _get_diffusion_model(
        coarse_shape=coarse_shape,
        downscale_factor=factor,
        full_fine_coords=full_fine_coords,
        static_inputs=static_inputs,
    )

    # Four of the eight global 45-degree coarse cells, crossing the 0/360 seam and
    # expressed in negative convention (physically 292.5, 337.5 and 22.5, 67.5).
    # Coarse-lat centers [6, 10] are interior, leaving fine margin above and below.
    coarse_lat = [6.0, 10.0]
    coarse_lon = [-67.5, -22.5, 22.5, 67.5]
    batch = make_batch_data(
        (1, len(coarse_lat), len(coarse_lon)), coarse_lat, coarse_lon
    )

    rolled = model.with_rolled_lon(torch.tensor(coarse_lon, dtype=torch.float32))
    # Anchoring on the cell center would leave no margin and raise here.
    fine_coords = rolled.get_fine_coords_for_batch(batch)

    # Each coarse cell is covered by exactly `factor` fine cells whose mean is the
    # coarse-cell center -- i.e. the fine grid stayed aligned to the coarse cells.
    recentered = fine_coords.lon.reshape(len(coarse_lon), factor).mean(dim=1).cpu()
    assert torch.allclose(recentered, torch.tensor(coarse_lon), atol=1e-3)


def test_checkpoint_config_topography_raises():
    with pytest.raises(ValueError):
        CheckpointModelConfig(
            checkpoint_path="/any/path.ckpt",
            fine_topography_path="/topo/path.nc",
        )


def test_checkpoint_model_build_raises_when_checkpoint_has_static_inputs(tmp_path):
    coarse_shape = (8, 16)
    fine_shape = (16, 32)
    static_inputs = make_static_inputs(fine_shape)
    model = _get_diffusion_model(
        coarse_shape=coarse_shape,
        downscale_factor=2,
        full_fine_coords=static_inputs.coords,
        predict_residual=True,
        use_fine_topography=True,
        static_inputs=static_inputs,
    )
    checkpoint_path = tmp_path / "test.ckpt"
    torch.save({"model": model.get_state()}, checkpoint_path)

    config = CheckpointModelConfig(
        checkpoint_path=str(checkpoint_path),
        static_inputs={"HGTsfc": "/any/path.nc"},
    )
    with pytest.raises(ValueError):
        config.build()


def test_checkpoint_model_build_with_fine_coordinates_path(tmp_path):
    """Old-format checkpoint (no full_fine_coords key, no coords in static_inputs)
    should load correctly when fine_coordinates_path is provided."""
    coarse_shape = (8, 16)
    fine_shape = (coarse_shape[0] * 2, coarse_shape[1] * 2)
    fine_coords = make_fine_coords(fine_shape)
    model = _get_diffusion_model(
        coarse_shape=coarse_shape,
        downscale_factor=2,
        full_fine_coords=fine_coords,
        use_fine_topography=False,
        static_inputs=StaticInputs(fields=[], coords=fine_coords),
    )
    state = model.get_state()
    # Simulate old checkpoint: no full_fine_coords, no coords in static_inputs
    del state["full_fine_coords"]
    state["static_inputs"] = None

    checkpoint_path = tmp_path / "test.ckpt"
    torch.save({"model": state}, checkpoint_path)

    # Write fine coords to a netCDF file
    coords_path = tmp_path / "coords.nc"
    xr.Dataset(
        {
            "lat": xr.DataArray(fine_coords.lat.numpy(), dims=["lat"]),
            "lon": xr.DataArray(fine_coords.lon.numpy(), dims=["lon"]),
        }
    ).to_netcdf(coords_path)

    config = CheckpointModelConfig(
        checkpoint_path=str(checkpoint_path),
        fine_coordinates_path=str(coords_path),
    )
    loaded_model = config.build()
    assert loaded_model.full_fine_coords is not None
    assert torch.equal(loaded_model.full_fine_coords.lat.cpu(), fine_coords.lat.cpu())
    assert torch.equal(loaded_model.full_fine_coords.lon.cpu(), fine_coords.lon.cpu())


def test_checkpoint_model_build_with_legacy_static_input_coords(tmp_path):
    """In-between-format checkpoint (no full_fine_coords key, legacy per-field
    coords in static_inputs) should load using the static input coordinates."""
    coarse_shape = (8, 16)
    fine_shape = (16, 32)
    static_inputs = make_static_inputs(fine_shape)
    fine_coords = static_inputs.coords
    model = _get_diffusion_model(
        coarse_shape=coarse_shape,
        downscale_factor=2,
        full_fine_coords=fine_coords,
        use_fine_topography=True,
        static_inputs=static_inputs,
    )
    state = model.get_state()
    # Simulate in-between checkpoint: no full_fine_coords, coords stored
    # per-field in static_inputs instead of at the top level
    del state["full_fine_coords"]
    coords_state = state["static_inputs"].pop("coords")
    for field_state in state["static_inputs"]["fields"]:
        field_state["coords"] = coords_state

    checkpoint_path = tmp_path / "test.ckpt"
    torch.save({"model": state}, checkpoint_path)

    loaded_model = CheckpointModelConfig(checkpoint_path=str(checkpoint_path)).build()
    assert torch.equal(loaded_model.full_fine_coords.lat.cpu(), fine_coords.lat.cpu())
    assert torch.equal(loaded_model.full_fine_coords.lon.cpu(), fine_coords.lon.cpu())


def test_checkpoint_model_build(tmp_path):
    """CheckpointModelConfig loads a modern checkpoint and restores the model."""
    coarse_shape = (8, 16)
    fine_shape = (16, 32)
    fine_coords = make_fine_coords(fine_shape)
    model = _get_diffusion_model(
        coarse_shape=coarse_shape,
        downscale_factor=2,
        full_fine_coords=fine_coords,
        use_fine_topography=False,
        static_inputs=StaticInputs(fields=[], coords=fine_coords),
    )
    checkpoint_path = tmp_path / "test.ckpt"
    torch.save({"model": model.get_state()}, checkpoint_path)

    loaded_model = CheckpointModelConfig(checkpoint_path=str(checkpoint_path)).build()
    assert all(
        torch.equal(p1, p2)
        for p1, p2 in zip(model.module.parameters(), loaded_model.module.parameters())
    )
    assert torch.equal(loaded_model.full_fine_coords.lat.cpu(), fine_coords.lat.cpu())
    assert torch.equal(loaded_model.full_fine_coords.lon.cpu(), fine_coords.lon.cpu())
    assert (
        not loaded_model.module.training
    ), "Module should be in eval mode after build() to disable dropout"


def test_build_raises_when_static_inputs_coords_mismatch_full_fine_coords():
    """Building with static_inputs whose coords differ from full_fine_coords raises."""
    coarse_shape = (8, 16)
    fine_shape = (16, 32)
    fine_coords = make_fine_coords(fine_shape)
    # Same shape but offset values — a different grid covering a different region
    shifted_coords = LatLonCoordinates(
        lat=fine_coords.lat + 10.0,
        lon=fine_coords.lon + 10.0,
    )
    with pytest.raises(ValueError):
        _get_diffusion_model(
            coarse_shape=coarse_shape,
            downscale_factor=2,
            full_fine_coords=fine_coords,
            use_fine_topography=False,
            static_inputs=StaticInputs(fields=[], coords=shifted_coords),
        )


def test_from_state_raises_for_unresolvable_old_checkpoint(tmp_path):
    """DiffusionModel.from_state raises clearly when checkpoint has no fine coords."""
    coarse_shape = (8, 16)
    fine_shape = (16, 32)
    fine_coords = make_fine_coords(fine_shape)
    model = _get_diffusion_model(
        coarse_shape=coarse_shape,
        downscale_factor=2,
        full_fine_coords=fine_coords,
        use_fine_topography=False,
        static_inputs=StaticInputs(fields=[], coords=fine_coords),
    )
    state = model.get_state()
    del state["full_fine_coords"]
    state["static_inputs"] = None

    with pytest.raises(ValueError, match="full_fine_coords"):
        DiffusionModel.from_state(state)


def test_DiffusionModel_from_state_places_coords_on_device():
    """from_state should place coordinate tensors on get_device()."""
    coarse_shape = (8, 16)
    fine_shape = (16, 32)
    fine_coords = make_fine_coords(fine_shape)
    model = _get_diffusion_model(
        coarse_shape=coarse_shape,
        downscale_factor=2,
        full_fine_coords=fine_coords,
        use_fine_topography=False,
        static_inputs=StaticInputs(fields=[], coords=fine_coords),
    )
    state = model.get_state()
    # force CPU tensors in state to test device transfer
    state["full_fine_coords"] = {
        k: v.cpu() for k, v in state["full_fine_coords"].items()
    }
    restored = DiffusionModel.from_state(state)
    device = get_device()
    assert restored.full_fine_coords.lat.device == device
    assert restored.full_fine_coords.lon.device == device


def test_DiffusionModel_from_state_decouples_coord_memory():
    """from_state should not share memory with the input state dict."""
    coarse_shape = (8, 16)
    fine_shape = (16, 32)
    fine_coords = make_fine_coords(fine_shape)
    model = _get_diffusion_model(
        coarse_shape=coarse_shape,
        downscale_factor=2,
        full_fine_coords=fine_coords,
        use_fine_topography=False,
        static_inputs=StaticInputs(fields=[], coords=fine_coords),
    )
    state = model.get_state()
    original_lat = state["full_fine_coords"]["lat"]
    restored = DiffusionModel.from_state(state)
    original_lat.fill_(999.0)
    assert restored.full_fine_coords.lat.max().item() < 999.0


def test_diffusion_model_config_backwards_compatible_no_sampler_type():
    """Old checkpoints saved without ``sampler_type`` must load with the
    Heun default so existing teacher checkpoints keep working unchanged."""
    coarse_shape = (8, 16)
    fine_shape = (16, 32)
    fine_coords = make_fine_coords(fine_shape)
    static_inputs = make_static_inputs(fine_shape)
    model = _get_diffusion_model(
        coarse_shape=coarse_shape,
        downscale_factor=2,
        full_fine_coords=fine_coords,
        use_fine_topography=True,
        static_inputs=static_inputs,
    )
    state = model.get_state()
    assert state["config"]["sampler_type"] == "heun"
    del state["config"]["sampler_type"]

    model_from_state = DiffusionModel.from_state(state)
    assert model_from_state.config.sampler_type == "heun"


def test_diffusion_model_generate_dispatches_to_fastgen_sampler(monkeypatch):
    coarse_shape = (8, 16)
    fine_shape = (16, 32)
    fine_coords = make_fine_coords(fine_shape)
    static_inputs = make_static_inputs(fine_shape)
    model = _get_diffusion_model(
        coarse_shape=coarse_shape,
        downscale_factor=2,
        full_fine_coords=fine_coords,
        use_fine_topography=True,
        static_inputs=static_inputs,
    )
    model.config = dataclasses.replace(model.config, sampler_type="fastgen")
    batch = make_paired_batch_data(coarse_shape, fine_shape, batch_size=2)

    fastgen_calls = {"count": 0}
    edm_calls = {"count": 0}
    original_fastgen = fme.downscaling.models.fastgen_sampler
    original_edm = fme.downscaling.models.edm_sampler

    def fake_fastgen(*args, **kwargs):
        fastgen_calls["count"] += 1
        return original_fastgen(*args, **kwargs)

    def fake_edm(*args, **kwargs):
        edm_calls["count"] += 1
        return original_edm(*args, **kwargs)

    monkeypatch.setattr(fme.downscaling.models, "fastgen_sampler", fake_fastgen)
    monkeypatch.setattr(fme.downscaling.models, "edm_sampler", fake_edm)

    model.generate_on_batch(batch)

    assert fastgen_calls["count"] == 1
    assert edm_calls["count"] == 0


def test__build_variable_loss_weight_tensor():
    weights = {"x": 0.5, "z": 2.0}
    out_names = ["x", "y", "z"]
    n_out_channels = len(out_names)
    result = _build_variable_loss_weight_tensor(weights, out_names)
    assert result.shape == (1, n_out_channels, 1, 1)
    loss = torch.rand(2, n_out_channels, 2, 2, device=get_device())
    weighted_loss = loss * result
    assert torch.allclose(weighted_loss[:, 0], loss[:, 0] * 0.5)
    assert torch.allclose(weighted_loss[:, 1], loss[:, 1])
    assert torch.allclose(weighted_loss[:, 2], loss[:, 2] * 2.0)


def _get_upsampling_test_model() -> DiffusionModel:
    fine_coords = make_fine_coords((16, 32))
    return _get_diffusion_model(
        coarse_shape=(8, 16),
        downscale_factor=2,
        full_fine_coords=fine_coords,
        use_fine_topography=False,
        static_inputs=StaticInputs(fields=[], coords=fine_coords),
        upsampling=UpsamplingConfig(mode="bilinear", align_corners=True),
    )


def test_upsampling_config_default_for_new_models():
    assert UpsamplingConfig() == UpsamplingConfig(mode="bicubic", align_corners=False)


def test_upsampling_config_raises_for_align_corners_with_unsupported_mode():
    with pytest.raises(ValueError, match="align_corners"):
        UpsamplingConfig(mode="nearest", align_corners=True)


def test_model_uses_configured_upsampling():
    model = _get_upsampling_test_model()
    coarse = torch.randn(2, 1, 8, 16, device=get_device())
    expected = interpolate(coarse, 2, mode="bilinear", align_corners=True)
    torch.testing.assert_close(model._interpolate(coarse), expected)
    assert not torch.allclose(
        model._interpolate(coarse),
        interpolate(coarse, 2, mode="bicubic", align_corners=False),
    )


def test_upsampling_config_round_trips_through_checkpoint(tmp_path):
    model = _get_upsampling_test_model()
    expected = UpsamplingConfig(mode="bilinear", align_corners=True)
    assert DiffusionModel.from_state(model.get_state()).config.upsampling == (expected)
    checkpoint_path = tmp_path / "test.ckpt"
    torch.save({"model": model.get_state()}, checkpoint_path)
    loaded = CheckpointModelConfig(checkpoint_path=str(checkpoint_path)).build()
    assert loaded.config.upsampling == expected


def test_upsampling_backwards_compatibility(tmp_path):
    """Checkpoints saved without upsampling config use the legacy settings."""
    model = _get_upsampling_test_model()
    state = model.get_state()
    del state["config"]["upsampling"]
    legacy = UpsamplingConfig(mode="bicubic", align_corners=True)
    assert DiffusionModel.from_state(state).config.upsampling == legacy
    checkpoint_path = tmp_path / "test.ckpt"
    torch.save({"model": state}, checkpoint_path)
    loaded = CheckpointModelConfig(checkpoint_path=str(checkpoint_path)).build()
    assert loaded.config.upsampling == legacy
    assert loaded.requires_training_patch_shape


@pytest.mark.parametrize(
    "upsampling, expected",
    [
        (UpsamplingConfig(mode="bicubic", align_corners=True), True),
        (UpsamplingConfig(mode="bicubic", align_corners=False), False),
        (UpsamplingConfig(mode="bilinear", align_corners=True), True),
        (UpsamplingConfig(mode="bilinear", align_corners=False), False),
        (UpsamplingConfig(mode="nearest"), False),
    ],
)
def test_upsampling_config_requires_training_patch_shape(upsampling, expected):
    assert upsampling.requires_training_patch_shape is expected


@pytest.mark.parametrize("key", ["module", "upsampling"])
def test_checkpoint_config_model_updates_raises_for_frozen_keys(key):
    with pytest.raises(ValueError, match=f"'{key}' cannot be updated"):
        CheckpointModelConfig(checkpoint_path="unused.ckpt", model_updates={key: {}})


def test_validate_upsampling_matches_state():
    model = _get_upsampling_test_model()
    model.validate_upsampling_matches_state(model.get_state())
    legacy_state = model.get_state()
    del legacy_state["config"]["upsampling"]
    with pytest.raises(ValueError, match="upsampling"):
        model.validate_upsampling_matches_state(legacy_state)


def test_upsampling_config_from_state():
    assert UpsamplingConfig.from_state(None) == UpsamplingConfig(
        mode="bicubic", align_corners=True
    )
    config = UpsamplingConfig(mode="bilinear", align_corners=False)
    assert UpsamplingConfig.from_state(dataclasses.asdict(config)) == config
