import os

import pytest
import torch
from torch import nn

from fme.ace.models.modulus.sfnonet import SphericalFourierNeuralOperatorNet
from fme.core.device import get_device
from fme.core.distributed import Distributed
from fme.core.models.conditional_sfno.benchmark import get_block_benchmark
from fme.core.testing.regression import validate_tensor

from .layers import Context, ContextConfig
from .s2convolutions import SpectralConvS2
from .sfnonet import LowRankPositionalEmbedding, SFNONetConfig, get_lat_lon_sfnonet

DIR = os.path.abspath(os.path.dirname(__file__))


@pytest.mark.parametrize(
    "conditional_embed_dim_scalar, conditional_embed_dim_labels, "
    "conditional_embed_dim_noise, "
    "conditional_embed_dim_pos, residual_filter_factor",
    [
        (0, 0, 0, 0, 1),
        (16, 8, 0, 0, 1),
        (16, 0, 16, 0, 1),
        (16, 15, 14, 13, 1),
        (0, 0, 0, 16, 1),
        (0, 0, 16, 0, 1),
        (16, 0, 0, 0, 4),
    ],
)
def test_can_call_sfnonet(
    conditional_embed_dim_scalar: int,
    conditional_embed_dim_labels: int,
    conditional_embed_dim_noise: int,
    conditional_embed_dim_pos: int,
    residual_filter_factor: int,
):
    input_channels = 2
    output_channels = 3
    img_shape = (9, 18)
    n_samples = 4
    device = get_device()
    params = SFNONetConfig(
        embed_dim=16,
        num_layers=2,
        filter_type="makani-linear",
    )
    model = get_lat_lon_sfnonet(
        params=params,
        img_shape=img_shape,
        in_chans=input_channels,
        out_chans=output_channels,
        context_config=ContextConfig(
            embed_dim_scalar=conditional_embed_dim_scalar,
            embed_dim_labels=conditional_embed_dim_labels,
            embed_dim_noise=conditional_embed_dim_noise,
            embed_dim_pos=conditional_embed_dim_pos,
        ),
    ).to(device)
    x = torch.randn(n_samples, input_channels, *img_shape, device=device)
    context_embedding = torch.randn(
        n_samples, conditional_embed_dim_scalar, device=device
    )
    context_embedding_labels = torch.randn(
        n_samples, conditional_embed_dim_labels, device=device
    )
    context_embedding_noise = torch.randn(
        n_samples, conditional_embed_dim_noise, *img_shape, device=device
    )
    context_embedding_pos = torch.randn(
        n_samples, conditional_embed_dim_pos, *img_shape, device=device
    )
    context = Context(
        embedding_scalar=context_embedding,
        labels=context_embedding_labels,
        noise=context_embedding_noise,
        embedding_pos=context_embedding_pos,
    )
    output = model(x, context)
    assert output.shape == (n_samples, output_channels, *img_shape)


def test_scale_factor_not_implemented():
    input_channels = 2
    output_channels = 3
    img_shape = (9, 18)
    device = get_device()
    params = SFNONetConfig(embed_dim=16, num_layers=2, scale_factor=2)
    with pytest.raises(NotImplementedError):
        # if this ever gets implemented, we need to instead test that the scale factor
        # is used to determine the nlat/nlon of the image in the network
        get_lat_lon_sfnonet(
            params=params,
            img_shape=img_shape,
            in_chans=input_channels,
            out_chans=output_channels,
            context_config=ContextConfig(
                embed_dim_scalar=0,
                embed_dim_noise=0,
                embed_dim_labels=0,
                embed_dim_pos=0,
            ),
        ).to(device)


def setup_sfnonet():
    input_channels = 2
    output_channels = 3
    img_shape = (9, 18)
    n_samples = 4
    conditional_embed_dim_scalar = 8
    conditional_embed_dim_labels = 4
    conditional_embed_dim_noise = 16
    conditional_embed_dim_pos = 0
    device = get_device()
    params = SFNONetConfig(embed_dim=16, num_layers=2, filter_type="linear")
    model = get_lat_lon_sfnonet(
        params=params,
        img_shape=img_shape,
        in_chans=input_channels,
        out_chans=output_channels,
        context_config=ContextConfig(
            embed_dim_scalar=conditional_embed_dim_scalar,
            embed_dim_labels=conditional_embed_dim_labels,
            embed_dim_noise=conditional_embed_dim_noise,
            embed_dim_pos=conditional_embed_dim_pos,
        ),
    ).to(device)
    # must initialize on CPU to get the same results on GPU
    x = torch.randn(n_samples, input_channels, *img_shape).to(device)
    context_embedding = torch.randn(n_samples, conditional_embed_dim_scalar).to(device)
    context_embedding_labels = torch.randn(
        n_samples, conditional_embed_dim_labels, device=device
    )
    context_embedding_noise = torch.randn(
        n_samples, conditional_embed_dim_noise, *img_shape, device=device
    ).to(device)
    context_embedding_pos = None
    context = Context(
        embedding_scalar=context_embedding,
        labels=context_embedding_labels,
        noise=context_embedding_noise,
        embedding_pos=context_embedding_pos,
    )
    return model, x, context


def test_sfnonet_output_is_unchanged():
    torch.manual_seed(0)
    model, x, context = setup_sfnonet()
    with torch.no_grad():
        output = model(x, context)
    validate_tensor(
        output,
        os.path.join(DIR, "testdata/test_sfnonet_output_is_unchanged.pt"),
    )


def load_or_cache_model_state(
    model: SphericalFourierNeuralOperatorNet,
    x: torch.Tensor,
    context: Context,
    path: str,
):
    if os.path.exists(path):
        data = torch.load(path, map_location=get_device())
        x = data.pop("x")
        context = Context.from_dict(data.pop("context"))
        model.load_state_dict(data)
    else:
        data = model.state_dict()
        data["x"] = x
        data["context"] = context.asdict()
        torch.save(data, path)
    return model, x, context


def test_sfnonet_output_from_checkpoint_is_unchanged():
    torch.manual_seed(0)
    model, x, context = setup_sfnonet()
    checkpoint_path = os.path.join(DIR, "testdata/test_sfnonet_checkpoint_input.pt")
    model, x, context = load_or_cache_model_state(model, x, context, checkpoint_path)
    with torch.no_grad():
        output = model(x, context)
    validate_tensor(
        output,
        os.path.join(DIR, "testdata/test_sfnonet_checkpoint_output.pt"),
    )


@pytest.mark.parametrize("normalize_big_skip", [True, False])
def test_all_inputs_get_layer_normed(normalize_big_skip: bool):
    torch.manual_seed(0)
    input_channels = 2
    output_channels = 3
    img_shape = (9, 18)
    n_samples = 4
    conditional_embed_dim_scalar = 8
    conditional_embed_dim_noise = 16
    conditional_embed_dim_labels = 3
    conditional_embed_dim_pos = 12
    device = get_device()

    class SetToZero(nn.Module):
        def __init__(self, *args, **kwargs):
            super().__init__()

        def forward(self, x):
            return torch.zeros_like(x)

    original_layer_norm = nn.LayerNorm
    try:
        nn.LayerNorm = SetToZero
        params = SFNONetConfig(
            embed_dim=16,
            num_layers=2,
            normalize_big_skip=normalize_big_skip,
            global_layer_norm=True,  # so it uses nn.LayerNorm
        )
        model = get_lat_lon_sfnonet(
            params=params,
            img_shape=img_shape,
            in_chans=input_channels,
            out_chans=output_channels,
            context_config=ContextConfig(
                embed_dim_scalar=conditional_embed_dim_scalar,
                embed_dim_noise=conditional_embed_dim_noise,
                embed_dim_labels=conditional_embed_dim_labels,
                embed_dim_pos=conditional_embed_dim_pos,
            ),
        ).to(device)
    finally:
        nn.LayerNorm = original_layer_norm
    x = torch.full((n_samples, input_channels, *img_shape), torch.nan).to(device)
    context_embedding = torch.randn(n_samples, conditional_embed_dim_scalar).to(device)
    context_embedding_noise = torch.randn(
        n_samples, conditional_embed_dim_noise, *img_shape
    ).to(device)
    context_embedding_labels = torch.randn(n_samples, conditional_embed_dim_labels).to(
        device
    )
    context_embedding_pos = torch.randn(
        n_samples, conditional_embed_dim_pos, *img_shape
    ).to(device)
    context = Context(
        embedding_scalar=context_embedding,
        embedding_pos=context_embedding_pos,
        noise=context_embedding_noise,
        labels=context_embedding_labels,
    )
    with torch.no_grad():
        output = model(x, context)
    if normalize_big_skip:
        assert not torch.isnan(output).any()
    else:
        assert torch.isnan(output).any()


@pytest.mark.skipif(
    get_device().type != "cuda",
    reason=(
        "This test is only relevant for CUDA since "
        "it's testing speed of SFNO blocks on GPU."
    ),
)  # noqa: E501
@pytest.mark.serial
def test_block_speed():
    ungrouped = get_block_benchmark(filter_num_groups=1).run_benchmark(
        iters=5, warmup=1
    )
    grouped = get_block_benchmark(filter_num_groups=8).run_benchmark(iters=5, warmup=1)
    assert grouped.timer.avg_time < ungrouped.timer.avg_time, (
        "Expected grouped DHConv to be faster than ungrouped, but got "
        f"{grouped.timer.avg_time:.6f} ms for grouped and "
        f"{ungrouped.timer.avg_time:.6f} ms for ungrouped."
    )
    assert grouped.memory.max_alloc < ungrouped.memory.max_alloc, (
        "Expected grouped DHConv to use less memory than ungrouped, but got "
        f"{grouped.memory.max_alloc / 1e6:.2f} MB for grouped and "
        f"{ungrouped.memory.max_alloc / 1e6:.2f} MB for ungrouped."
    )


def _make_spectral_conv(
    nlat, nlon, embed_dim, preserve_global_mean, bias=False, spectral_ratio=1.0
):
    dist = Distributed.get_instance()
    modes_lat = nlat
    modes_lon = nlon // 2 + 1
    sht = dist.get_sht(
        nlat, nlon, lmax=modes_lat, mmax=modes_lon, grid="legendre-gauss"
    )
    isht = dist.get_isht(
        nlat, nlon, lmax=modes_lat, mmax=modes_lon, grid="legendre-gauss"
    )
    conv = SpectralConvS2(
        sht,
        isht,
        embed_dim,
        embed_dim,
        bias=bias,
        preserve_global_mean=preserve_global_mean,
        spectral_ratio=spectral_ratio,
    )
    return conv, sht


def test_filter_preserves_global_mean():
    torch.manual_seed(0)
    nlat, nlon, embed_dim = 16, 32, 8
    device = get_device()
    conv, sht = _make_spectral_conv(nlat, nlon, embed_dim, preserve_global_mean=True)
    conv = conv.to(device)
    sht = sht.to(device)

    x = torch.randn(2, embed_dim, nlat, nlon, device=device)
    with torch.no_grad():
        output, _ = conv(x)

    x_spectral = sht(x.float())
    out_spectral = sht(output.float())
    torch.testing.assert_close(
        out_spectral[:, :, 0, :], x_spectral[:, :, 0, :], atol=1e-5, rtol=1e-5
    )


def test_filter_preserves_global_mean_with_spectral_ratio():
    """With spectral_ratio < 1, preserve_global_mean still bypasses the l=0
    per-mode weight: its output is discarded, so mutating it does not change the
    forward output and it receives no gradient."""
    torch.manual_seed(0)
    nlat, nlon, embed_dim = 16, 32, 8
    device = get_device()
    conv, _ = _make_spectral_conv(
        nlat, nlon, embed_dim, preserve_global_mean=True, spectral_ratio=0.5
    )
    conv = conv.to(device)
    assert conv.spectral_channels == embed_dim // 2

    x = torch.randn(2, embed_dim, nlat, nlon, device=device)
    with torch.no_grad():
        baseline, _ = conv(x)
        conv.weight[:, 0] += 10.0  # l=0 row of the per-mode weight
        perturbed, _ = conv(x)
    torch.testing.assert_close(perturbed, baseline, atol=1e-5, rtol=1e-5)

    conv(x)[0].sum().backward()
    assert torch.all(conv.weight.grad[:, 0] == 0)
    assert not torch.all(conv.weight.grad[:, 1:] == 0)


def test_sfnonet_spectral_ratio_end_to_end():
    """End-to-end: SFNO with spectral_ratio < 1 builds, forwards, and shrinks
    the per-block spectral weight tensor."""
    torch.manual_seed(0)
    input_channels = 2
    output_channels = 3
    embed_dim = 16
    img_shape = (9, 18)
    device = get_device()
    params = SFNONetConfig(
        embed_dim=embed_dim,
        num_layers=2,
        filter_type="linear",
        spectral_ratio=0.5,
    )
    model = get_lat_lon_sfnonet(
        params=params,
        img_shape=img_shape,
        in_chans=input_channels,
        out_chans=output_channels,
    ).to(device)
    x = torch.randn(2, input_channels, *img_shape, device=device)
    context = Context(
        embedding_scalar=torch.zeros(2, 0, device=device),
        labels=torch.zeros(2, 0, device=device),
        noise=None,
        embedding_pos=None,
    )
    output = model(x, context)
    assert output.shape == (2, output_channels, *img_shape)
    output.sum().backward()
    for block in model.blocks:
        spectral_conv = block.filter.filter
        assert spectral_conv.spectral_channels == embed_dim // 2
        assert spectral_conv.weight.shape[-2] == embed_dim // 2
        assert spectral_conv.weight.shape[-3] == embed_dim // 2
        assert spectral_conv.pre_proj is not None
        assert spectral_conv.post_proj is not None
        assert spectral_conv.weight.grad is not None
        assert spectral_conv.pre_proj.weight.grad is not None
        assert spectral_conv.post_proj.weight.grad is not None


def test_sfnonet_spectral_ratio_rejects_non_linear_filter():
    with pytest.raises(NotImplementedError, match="filter_type='linear'"):
        SFNONetConfig(
            embed_dim=16,
            num_layers=2,
            filter_type="makani-linear",
            spectral_ratio=0.5,
        )


def test_sfnonet_spectral_ratio_allows_preserve_global_mean():
    # spectral_ratio < 1 and filter_preserves_global_mean are now compatible:
    # the l=0 coefficient is restored in full-channel grid space, outside the
    # reduced-channel bottleneck.
    SFNONetConfig(
        embed_dim=16,
        num_layers=2,
        filter_type="linear",
        spectral_ratio=0.5,
        filter_preserves_global_mean=True,
    )


def test_sfnonet_spectral_ratio_rejects_local_blocks():
    with pytest.raises(NotImplementedError, match="local_blocks"):
        SFNONetConfig(
            embed_dim=16,
            num_layers=2,
            filter_type="linear",
            spectral_ratio=0.5,
            local_blocks=[0],
        )


def test_sfnonet_spectral_ratio_rejects_indivisible_groups():
    # 8 * 0.25 -> 2 spectral channels, not divisible by filter_num_groups=4
    with pytest.raises(ValueError, match="filter_num_groups"):
        SFNONetConfig(
            embed_dim=8,
            num_layers=2,
            filter_type="linear",
            spectral_ratio=0.25,
            filter_num_groups=4,
        )


def test_sfnonet_spectral_ratio_preserve_global_mean_end_to_end():
    """Combined spectral_ratio < 1 and filter_preserves_global_mean: the model
    builds, forwards, and backpropagates through the reduced-channel projections
    while the l=0 per-mode weight stays bypassed."""
    torch.manual_seed(0)
    input_channels = 2
    output_channels = 3
    embed_dim = 16
    img_shape = (9, 18)
    device = get_device()
    params = SFNONetConfig(
        embed_dim=embed_dim,
        num_layers=2,
        filter_type="linear",
        spectral_ratio=0.5,
        filter_preserves_global_mean=True,
    )
    model = get_lat_lon_sfnonet(
        params=params,
        img_shape=img_shape,
        in_chans=input_channels,
        out_chans=output_channels,
    ).to(device)
    x = torch.randn(2, input_channels, *img_shape, device=device)
    context = Context(
        embedding_scalar=torch.zeros(2, 0, device=device),
        labels=torch.zeros(2, 0, device=device),
        noise=None,
        embedding_pos=None,
    )
    output = model(x, context)
    assert output.shape == (2, output_channels, *img_shape)
    output.sum().backward()
    for block in model.blocks:
        spectral_conv = block.filter.filter
        assert spectral_conv._preserve_global_mean
        assert spectral_conv.spectral_channels == embed_dim // 2
        assert spectral_conv.weight.grad is not None
        # l=0 per-mode weight is bypassed; the other modes still train.
        assert torch.all(spectral_conv.weight.grad[:, 0] == 0)
        assert not torch.all(spectral_conv.weight.grad[:, 1:] == 0)
        assert spectral_conv.pre_proj.weight.grad is not None
        assert spectral_conv.post_proj.weight.grad is not None


@pytest.mark.parallel
def test_sfnonet_spectral_ratio_preserve_global_mean_spatial_parallel():
    """spectral_ratio < 1 with filter_preserves_global_mean builds and forwards
    under spatial parallelism: the l=0 passthrough is a spectral-domain copy on
    the l_start == 0 rank, distributed exactly like the spectral_ratio == 1
    path, so it needs no full-grid quadrature and no rejection."""
    torch.manual_seed(0)
    dist = Distributed.get_instance()
    if not dist.has_spatial_parallelism:
        pytest.skip("no spatial parallelism in this configuration")
    embed_dim = 16
    img_shape = (8, 16)  # divides evenly across spatial ranks
    device = get_device()
    params = SFNONetConfig(
        embed_dim=embed_dim,
        num_layers=2,
        filter_type="linear",
        spectral_ratio=0.5,
        filter_preserves_global_mean=True,
    )
    model = get_lat_lon_sfnonet(
        params=params, img_shape=img_shape, in_chans=2, out_chans=2
    ).to(device)
    x_global = torch.randn(2, 2, *img_shape, device=device)
    h_slice, w_slice = dist.get_local_slices(img_shape)
    x_local = x_global[..., h_slice, w_slice]
    context = Context(
        embedding_scalar=torch.zeros(2, 0, device=device),
        labels=torch.zeros(2, 0, device=device),
        noise=None,
        embedding_pos=None,
    )
    output = model(x_local, context)
    assert output.shape == (2, 2, *x_local.shape[-2:])
    output.sum().backward()


def test_filter_preserves_global_mean_allows_grad():
    torch.manual_seed(0)
    input_channels = 2
    output_channels = 3
    img_shape = (9, 18)
    device = get_device()
    params = SFNONetConfig(
        embed_dim=16,
        num_layers=2,
        filter_type="linear",
        filter_preserves_global_mean=True,
    )
    model = get_lat_lon_sfnonet(
        params=params,
        img_shape=img_shape,
        in_chans=input_channels,
        out_chans=output_channels,
    ).to(device)
    x = torch.randn(2, input_channels, *img_shape, device=device)
    context = Context(
        embedding_scalar=torch.zeros(2, 0, device=device),
        labels=torch.zeros(2, 0, device=device),
        noise=None,
        embedding_pos=None,
    )
    output = model(x, context)
    assert output.shape == (2, output_channels, *img_shape)
    output.sum().backward()
    for block in model.blocks:
        weight = block.filter.filter.weight
        assert weight.grad is not None
        assert not torch.all(weight.grad == 0)


def _make_clip_model(
    embed_dim: int = 16,
    num_layers: int = 2,
    img_shape: tuple[int, int] = (9, 18),
):
    device = get_device()
    params = SFNONetConfig(
        embed_dim=embed_dim,
        num_layers=num_layers,
        filter_type="linear",
        clip_latent_global_means=True,
    )
    model = get_lat_lon_sfnonet(
        params=params,
        img_shape=img_shape,
        in_chans=2,
        out_chans=2,
    ).to(device)
    context = Context(
        embedding_scalar=torch.zeros(4, 0, device=device),
        labels=torch.zeros(4, 0, device=device),
        noise=None,
        embedding_pos=None,
    )
    return model, context, device


def test_clip_latent_global_means_envelope_starts_uninitialized():
    torch.manual_seed(0)
    model, _, _ = _make_clip_model()
    assert torch.isinf(model._gm_min).all() and (model._gm_min > 0).all()
    assert torch.isinf(model._gm_max).all() and (model._gm_max < 0).all()


def test_clip_latent_global_means_envelope_tracked_in_training():
    torch.manual_seed(0)
    model, ctx, device = _make_clip_model()
    x = torch.randn(4, 2, 9, 18, device=device)
    model.train()
    with torch.no_grad():
        model(x, ctx)
    assert torch.isfinite(model._gm_min).all()
    assert torch.isfinite(model._gm_max).all()
    assert (model._gm_max >= model._gm_min).all()
    # A larger-magnitude batch should widen the envelope.
    gm_min_before = model._gm_min.clone()
    gm_max_before = model._gm_max.clone()
    x_big = 10.0 * torch.randn(4, 2, 9, 18, device=device)
    with torch.no_grad():
        model(x_big, ctx)
    assert (model._gm_min <= gm_min_before).all()
    assert (model._gm_max >= gm_max_before).all()


def test_clip_latent_global_means_eval_with_uninitialized_envelope_is_identity():
    # Before any training-mode forward, the envelope is at sentinels and
    # eval-mode clipping must be a no-op.
    torch.manual_seed(0)
    device = get_device()
    params_clip = SFNONetConfig(
        embed_dim=16,
        num_layers=2,
        filter_type="linear",
        clip_latent_global_means=True,
    )
    params_no_clip = SFNONetConfig(
        embed_dim=16,
        num_layers=2,
        filter_type="linear",
        clip_latent_global_means=False,
    )
    torch.manual_seed(0)
    model_clip = get_lat_lon_sfnonet(
        params=params_clip, img_shape=(9, 18), in_chans=2, out_chans=2
    ).to(device)
    torch.manual_seed(0)
    model_no_clip = get_lat_lon_sfnonet(
        params=params_no_clip, img_shape=(9, 18), in_chans=2, out_chans=2
    ).to(device)
    model_clip.eval()
    model_no_clip.eval()
    x = torch.randn(4, 2, 9, 18, device=device)
    ctx = Context(
        embedding_scalar=torch.zeros(4, 0, device=device),
        labels=torch.zeros(4, 0, device=device),
        noise=None,
        embedding_pos=None,
    )
    with torch.no_grad():
        out_clip = model_clip(x, ctx)
        out_no_clip = model_no_clip(x, ctx)
    torch.testing.assert_close(out_clip, out_no_clip)


def test_clip_latent_global_means_eval_shifts_when_outside_envelope():
    # With a tight known envelope, eval must clamp the latent's per-channel
    # spatial mean into the envelope via a spatially-constant shift.
    torch.manual_seed(0)
    model, ctx, device = _make_clip_model()
    model.eval()
    latents = []
    handle = model.blocks[0].register_forward_pre_hook(
        lambda _module, args: latents.append(args[0].detach().clone())
    )
    x = 10.0 * torch.randn(4, 2, 9, 18, device=device)
    with torch.no_grad():
        # First forward with the envelope at sentinels: no clipping, so the
        # hook captures the raw latent.
        model(x, ctx)
        # Force envelope to a tight range; any latent mean outside it must
        # be clipped on the second forward.
        model._gm_min.fill_(-0.01)
        model._gm_max.fill_(0.01)
        model(x, ctx)
    handle.remove()
    raw_latent, clipped_latent = latents
    raw_means = raw_latent.mean(dim=(-2, -1), keepdim=True)
    clipped_means = clipped_latent.mean(dim=(-2, -1), keepdim=True)
    # The scenario must actually exercise clipping.
    assert (raw_means.abs() > 0.01).any()
    # Means are clamped into the envelope...
    torch.testing.assert_close(clipped_means, raw_means.clamp(min=-0.01, max=0.01))
    # ...via a spatially-constant per-channel shift that preserves anomalies.
    torch.testing.assert_close(clipped_latent - clipped_means, raw_latent - raw_means)


def test_clip_latent_global_means_lazy_reset():
    torch.manual_seed(0)
    model, ctx, device = _make_clip_model()
    x = torch.randn(4, 2, 9, 18, device=device)
    model.train()
    with torch.no_grad():
        model(x, ctx)
    gm_min_after_epoch1 = model._gm_min.clone()
    gm_max_after_epoch1 = model._gm_max.clone()
    assert torch.isfinite(gm_min_after_epoch1).all()

    # Requesting a reset should not immediately wipe the envelope.
    model.request_latent_global_mean_envelope_reset()
    torch.testing.assert_close(model._gm_min, gm_min_after_epoch1)
    torch.testing.assert_close(model._gm_max, gm_max_after_epoch1)

    # Eval between request and next training forward sees the prior envelope.
    model.eval()
    with torch.no_grad():
        model(x, ctx)
    torch.testing.assert_close(model._gm_min, gm_min_after_epoch1)
    torch.testing.assert_close(model._gm_max, gm_max_after_epoch1)

    # The first subsequent training forward performs the reset, then
    # records new statistics from that batch alone.
    model.train()
    x_new = 0.5 * torch.randn(4, 2, 9, 18, device=device)
    with torch.no_grad():
        model(x_new, ctx)
    assert not torch.allclose(model._gm_min, gm_min_after_epoch1)
    assert not torch.allclose(model._gm_max, gm_max_after_epoch1)


@pytest.mark.parallel
def test_clip_latent_global_means_envelope_synchronized_across_ranks():
    """The envelope must be min/max-reduced across data-parallel ranks.

    Each data-parallel rank feeds a differently-scaled input, so local batch
    envelopes differ across ranks. After a training-mode forward the envelope
    must contain the local batch means and be identical across the
    data-parallel group (a further reduction must be a no-op).
    """
    torch.manual_seed(0)
    dist = Distributed.get_instance()
    img_shape = (8, 16)  # divides evenly across spatial ranks
    model, ctx, device = _make_clip_model(img_shape=img_shape)
    x_global = torch.randn(4, 2, *img_shape, device=device)
    h_slice, w_slice = dist.get_local_slices(img_shape)
    x_local = x_global[..., h_slice, w_slice] * (1.0 + dist.data_parallel_rank)

    latents = []
    handle = model.blocks[0].register_forward_pre_hook(
        lambda _module, args: latents.append(args[0].detach().clone())
    )
    model.train()
    with torch.no_grad():
        model(x_local, ctx)
    handle.remove()
    (latent,) = latents
    local_means = latent.mean(dim=(-2, -1), keepdim=True)

    # The envelope contains every local sample's per-channel mean.
    assert (model._gm_min <= local_means).all()
    assert (model._gm_max >= local_means).all()

    # All ranks in the data-parallel group hold the same envelope, so a
    # further reduction is a no-op. Without the cross-rank reduction in
    # forward, the differently-scaled inputs would leave ranks with
    # different envelopes and this reduction would change the values.
    torch.testing.assert_close(dist.reduce_min(model._gm_min.clone()), model._gm_min)
    torch.testing.assert_close(dist.reduce_max(model._gm_max.clone()), model._gm_max)


def _grads_after_backward(checkpointing: int):
    """Gradient of every parameter after one backward at a checkpointing level."""
    img_shape = (9, 18)
    n_samples, n_channels = 2, 2
    device = get_device()
    torch.manual_seed(0)
    params = SFNONetConfig(
        embed_dim=16,
        num_layers=2,
        filter_type="linear",
        checkpointing=checkpointing,
    )
    model = get_lat_lon_sfnonet(
        params=params,
        img_shape=img_shape,
        in_chans=n_channels,
        out_chans=n_channels,
    ).to(device)
    context = Context(
        embedding_scalar=torch.zeros(n_samples, 0, device=device),
        labels=torch.zeros(n_samples, 0, device=device),
        noise=None,
        embedding_pos=None,
    )
    torch.manual_seed(1234)
    x = torch.randn(n_samples, n_channels, *img_shape, device=device)
    model(x, context).square().mean().backward()
    return {
        name: param.grad.clone() if param.grad is not None else None
        for name, param in model.named_parameters()
    }


@pytest.mark.parametrize("checkpointing", [1, 2, 3])
def test_checkpointing_gradients_match_uncheckpointed(checkpointing):
    """Checkpointing recomputes activations, so it must not change gradients.

    A dropped gradient fails here too: the reentrant checkpoint variant leaves
    the encoder's parameters at grad=None, which no longer matches the
    uncheckpointed reference.
    """
    reference = _grads_after_backward(0)
    actual = _grads_after_backward(checkpointing)
    assert set(actual) == set(reference)
    for name, grad in reference.items():
        torch.testing.assert_close(actual[name], grad, msg=f"gradient for {name}")


def _latent_before_blocks(model, x: torch.Tensor, ctx: Context) -> torch.Tensor:
    """The latent entering the first block, i.e. after any envelope clipping."""
    latents: list[torch.Tensor] = []
    handle = model.blocks[0].register_forward_pre_hook(
        lambda _module, args: latents.append(args[0].detach().clone())
    )
    with torch.no_grad():
        model(x, ctx)
    handle.remove()
    (latent,) = latents
    return latent


def _reference_clip(
    latent: torch.Tensor, gm_min: torch.Tensor, gm_max: torch.Tensor
) -> torch.Tensor:
    """The previous branchy implementation of eval-mode envelope clipping."""
    global_means = latent.mean(dim=(-2, -1), keepdim=True)
    if torch.isfinite(gm_max).all():
        clipped = torch.clamp(global_means, min=gm_min, max=gm_max)
        return latent + (clipped - global_means)
    return latent


@pytest.mark.parametrize("envelope_set", [False, True])
def test_clip_latent_global_means_eval_matches_branchy_reference(envelope_set: bool):
    """Eval clipping is bit-identical to the previous `if`-based version, both
    before any training forward (sentinel envelope, no-op) and after one
    (finite envelope, clamp-and-shift)."""
    torch.manual_seed(0)
    model, ctx, device = _make_clip_model()
    x = 10.0 * torch.randn(4, 2, 9, 18, device=device)
    model.eval()
    raw_latent = _latent_before_blocks(model, x, ctx)  # sentinels: unclipped
    if envelope_set:
        model._gm_min.fill_(-0.01)
        model._gm_max.fill_(0.01)
        assert (raw_latent.mean(dim=(-2, -1)).abs() > 0.01).any()
    actual = _latent_before_blocks(model, x, ctx)
    expected = _reference_clip(raw_latent, model._gm_min, model._gm_max)
    assert torch.equal(actual, expected)
    assert torch.isfinite(actual).all()


@pytest.mark.parametrize("envelope_set", [False, True])
def test_clip_latent_global_means_eval_has_no_graph_breaks(envelope_set: bool):
    """The sentinel check must not branch on a tensor value in Python, which
    would split the compiled forward into three graphs."""
    torch.manual_seed(0)
    model, ctx, device = _make_clip_model()
    if envelope_set:
        model._gm_min.fill_(-0.01)
        model._gm_max.fill_(0.01)
    model.eval()
    x = torch.randn(4, 2, 9, 18, device=device)
    torch._dynamo.reset()
    try:
        explanation = torch._dynamo.explain(model)(x, ctx)
    finally:
        torch._dynamo.reset()
    assert explanation.graph_break_count == 0, explanation.break_reasons
    assert explanation.graph_count == 1


def _no_context(n_samples: int, device) -> Context:
    return Context(
        embedding_scalar=torch.zeros(n_samples, 0, device=device),
        labels=torch.zeros(n_samples, 0, device=device),
        noise=None,
        embedding_pos=None,
    )


def test_pos_embed_rank_none_uses_full_pos_embed():
    params = SFNONetConfig(embed_dim=16, num_layers=1)
    assert params.pos_embed_rank is None
    model = get_lat_lon_sfnonet(
        params=params, img_shape=(9, 18), in_chans=2, out_chans=2
    )
    assert model.pos_embed is not None
    assert model.pos_embed.shape == (1, 16, 9, 18)
    assert model.low_rank_pos_embed is None
    assert not any("low_rank_pos_embed" in k for k in model.state_dict())


def test_low_rank_pos_embed():
    torch.manual_seed(0)
    embed_dim, rank, img_shape = 16, 3, (9, 18)
    device = get_device()
    params = SFNONetConfig(embed_dim=embed_dim, num_layers=1, pos_embed_rank=rank)
    model = get_lat_lon_sfnonet(
        params=params, img_shape=img_shape, in_chans=2, out_chans=2
    ).to(device)
    assert model.pos_embed is None
    assert model.low_rank_pos_embed is not None
    assert model.low_rank_pos_embed.basis.shape == (rank, *img_shape)
    assert model.low_rank_pos_embed.weight.shape == (embed_dim, rank)
    x = torch.randn(4, 2, *img_shape, device=device)
    output = model(x, _no_context(4, device))
    assert output.shape == (4, 2, *img_shape)
    output.sum().backward()
    assert model.low_rank_pos_embed.basis.grad is not None
    assert model.low_rank_pos_embed.basis.grad.abs().sum() > 0
    assert model.low_rank_pos_embed.weight.grad is not None
    assert model.low_rank_pos_embed.weight.grad.abs().sum() > 0


def test_low_rank_pos_embed_matches_full_embedding_it_represents():
    """The low-rank model gives the same output as a full-embedding model whose
    pos_embed is set to the low-rank product."""
    torch.manual_seed(0)
    img_shape = (9, 18)
    device = get_device()
    low_rank = get_lat_lon_sfnonet(
        params=SFNONetConfig(embed_dim=16, num_layers=1, pos_embed_rank=2),
        img_shape=img_shape,
        in_chans=2,
        out_chans=2,
    ).to(device)
    full = get_lat_lon_sfnonet(
        params=SFNONetConfig(embed_dim=16, num_layers=1),
        img_shape=img_shape,
        in_chans=2,
        out_chans=2,
    ).to(device)
    state = {
        k: v for k, v in low_rank.state_dict().items() if "low_rank_pos_embed" not in k
    }
    assert low_rank.low_rank_pos_embed is not None
    state["pos_embed"] = low_rank.low_rank_pos_embed(slice(None), slice(None))
    full.load_state_dict(state)
    x = torch.randn(2, 2, *img_shape, device=device)
    context = _no_context(2, device)
    torch.testing.assert_close(low_rank(x, context), full(x, context))


def test_low_rank_pos_embed_init_std_matches_full():
    torch.manual_seed(0)
    embedding = LowRankPositionalEmbedding(embed_dim=256, rank=8, img_shape=(64, 128))
    std = embedding(slice(None), slice(None)).std().item()
    assert std == pytest.approx(0.02, rel=0.1)


@pytest.mark.parametrize(
    "pos_embed_rank, pos_embed, match",
    [
        (0, True, "must be positive"),
        (-1, True, "must be positive"),
        (4, False, "requires pos_embed"),
        (16, True, "must be less than embed_dim"),
        (17, True, "must be less than embed_dim"),
    ],
)
def test_pos_embed_rank_validation(pos_embed_rank: int, pos_embed: bool, match: str):
    with pytest.raises(ValueError, match=match):
        SFNONetConfig(embed_dim=16, pos_embed_rank=pos_embed_rank, pos_embed=pos_embed)


def test_pos_embed_rank_below_embed_dim_is_valid():
    SFNONetConfig(embed_dim=16, pos_embed_rank=15)


@pytest.mark.parallel
def test_low_rank_pos_embed_spatial_parallel():
    """The low-rank embedding forwards and backpropagates under spatial parallelism."""
    torch.manual_seed(0)
    dist = Distributed.get_instance()
    if not dist.has_spatial_parallelism:
        pytest.skip("no spatial parallelism in this configuration")
    img_shape = (8, 16)  # divides evenly across spatial ranks
    device = get_device()
    model = get_lat_lon_sfnonet(
        params=SFNONetConfig(embed_dim=16, num_layers=1, pos_embed_rank=2),
        img_shape=img_shape,
        in_chans=2,
        out_chans=2,
    ).to(device)
    assert model.low_rank_pos_embed is not None
    h_slice, w_slice = dist.get_local_slices(img_shape)
    x_local = torch.randn(2, 2, img_shape[0], img_shape[1], device=device)[
        ..., h_slice, w_slice
    ]
    output = model(x_local, _no_context(2, device))
    assert output.shape == (2, 2, *x_local.shape[-2:])
    output.sum().backward()
    assert model.low_rank_pos_embed.basis.grad is not None
    assert model.low_rank_pos_embed.weight.grad is not None
