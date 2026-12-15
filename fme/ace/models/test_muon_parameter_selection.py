"""Muon's parameter selection on every registered architecture used with
Muon: which matrices it leaves to AdamW, and where it differs from the former
rule (every parameter with ndim >= 2 to Muon) with the adamw_names list
configs used to carry."""

import dataclasses
import datetime
from collections.abc import Callable
from typing import Any

import pytest
import torch
import torch.nn as nn

import fme.ace  # noqa: F401  (registers the architectures)
from fme.ace.models.healpix.healpix_blocks import (
    AvgPoolDownsamplingBlockConfig,
    BasicConvBlockConfig,
    ConvNeXtBlockConfig,
    TransposedConvUpsampleBlockConfig,
)
from fme.ace.models.healpix.healpix_decoder import UNetDecoderConfig
from fme.ace.models.healpix.healpix_encoder import UNetEncoderConfig
from fme.ace.registry.hpx import HEALPixUNetBuilder
from fme.ace.step.fcn3 import FCN3Config
from fme.core.coordinates import HybridSigmaPressureCoordinate, LatLonCoordinates
from fme.core.dataset_info import DatasetInfo
from fme.core.muon_weight_parameter import MuonWeightParameter
from fme.core.optimization import (
    _GROUPED_LAYER_TYPES,
    _muon_weight_groups,
    _split_muon_parameters,
)
from fme.core.registry.module import ModuleSelector
from fme.core.spectral_filter_parameter import SpectralFilterParameter
from fme.downscaling.modules.diffusion_registry import (
    UNetDiffusionSong,
    UNetDiffusionSongv2,
)

# the adamw_names list Muon configs carried under the former ndim >= 2 rule
STANDARD_ADAMW_NAMES = (
    "pos_embed",
    "W_scale",
    "W_bias",
    "gamma",
    "diagnostic_init",
    "hidden_init",
    "filter.bias",
)

_NC_SFNO = dict(embed_dim=8, noise_embed_dim=4, num_layers=2)
_SWIN = dict(
    embed_dim=32,
    num_heads=[2, 4, 4, 2],
    window_size=[4, 4],
    mlp_ratio=2.0,
    drop_path_rate=0.0,
)
_LOCAL_NET = dict(
    embed_dim=8,
    block_types=["disco", "conv1x1"],
    noise_embed_dim=4,
    context_pos_embed_dim=4,
)

# ConditionalLayerNorm and FiLM projection weights, which the standard
# adamw_names sent to AdamW
CONDITIONAL_NORM = tuple(
    f"W_{kind}{suffix}.weight"
    for kind in ("scale", "bias")
    for suffix in ("", "_2d", "_pos", "_labels")
)

_UNET: dict[str, Any] = dict(
    model_channels=4,
    channel_mult=[1, 2],
    num_blocks=1,
    attn_resolutions=[8],
)


def _healpix_unet() -> nn.Module:
    encoder = UNetEncoderConfig(
        conv_block=ConvNeXtBlockConfig(),
        down_sampling_block=AvgPoolDownsamplingBlockConfig(pooling=2),
        n_channels=[8, 16],
        n_layers=[1, 1],
    )
    decoder = UNetDecoderConfig(
        conv_block=ConvNeXtBlockConfig(),
        up_sampling_block=TransposedConvUpsampleBlockConfig(stride=2),
        output_layer=BasicConvBlockConfig(n_layers=1, kernel_size=1),
        n_channels=[16, 8],
        n_layers=[1, 1],
    )
    return HEALPixUNetBuilder(
        encoder=encoder, decoder=decoder, hpx_padding_mode="karlbauer"
    )._build(input_channels=3, output_channels=3)


def _dataset_info(labels: set[str]) -> DatasetInfo:
    return DatasetInfo(
        horizontal_coordinates=LatLonCoordinates(
            lat=torch.linspace(-80, 80, 16), lon=torch.linspace(0, 350, 32)
        ),
        vertical_coordinate=HybridSigmaPressureCoordinate(
            ak=torch.arange(7), bk=torch.arange(7)
        ),
        timestep=datetime.timedelta(hours=6),
        all_labels=labels,
    )


def _fcn3() -> nn.Module:
    return FCN3Config(scale_factor=2, num_layers=2).build(
        n_atmo_channels=4,
        n_atmo_groups=2,
        n_surf_channels=2,
        n_aux_channels=2,
        n_atmo_diagnostic_channels=1,
        n_surf_diagnostic_channels=1,
        dataset_info=_dataset_info(labels=set()),
    )


def _downscaling_unet(builder) -> nn.Module:
    return builder.build(2, 2, coarse_shape=(8, 8), downscale_factor=2, sigma_data=1.0)


@dataclasses.dataclass
class _Case:
    """
    Parameters:
        type: Registered module type.
        config: Module config.
        raw_matrices: Substrings naming every parameter with ndim >= 2 that
            is neither a Linear/Conv/ConvTranspose/DISCO weight, a
            MuonWeightParameter nor a SpectralFilterParameter (all AdamW).
        to_adamw: Substrings naming every parameter that the former ndim >= 2
            rule with STANDARD_ADAMW_NAMES put on Muon and that now goes to
            AdamW with no adamw_names (raw matrices, and weights whose Muon
            matrices are vectors).
        to_muon: Substrings naming every parameter that the former rule with
            STANDARD_ADAMW_NAMES put on AdamW and that now goes to Muon with
            no adamw_names (as it did under the former rule with no
            adamw_names).
        regrouped: Substrings naming every Muon parameter that Muon now
            orthogonalizes per group (a grouped convolution with groups > 1)
            instead of as one (shape[0], -1) matrix.
        labels: Whether to build with label conditioning.
        build: Builds the module instead of the registered ``type``.
    """

    type: str
    config: dict[str, Any]
    raw_matrices: tuple[str, ...]
    to_adamw: tuple[str, ...] = ()
    to_muon: tuple[str, ...] = ()
    regrouped: tuple[str, ...] = ()
    labels: bool = False
    build: Callable[[], nn.Module] | None = None


CASES = {
    "noise_conditioned_sfno": _Case(
        "NoiseConditionedSFNO",
        dict(
            _NC_SFNO,
            operator_type="dhconv",
            affine_norms=True,
            normalize_big_skip=True,
            filter_num_groups=2,
            spectral_ratio=0.5,
        ),
        raw_matrices=("pos_embed", "filter.bias"),
        to_muon=CONDITIONAL_NORM,
    ),
    "noise_conditioned_sfno_lora_context_pos": _Case(
        "NoiseConditionedSFNO",
        dict(
            _NC_SFNO,
            pos_embed=False,
            context_pos_embed_dim=4,
            normalize_big_skip=True,
            lora_rank=2,
            spectral_lora_rank=2,
        ),
        raw_matrices=("pos_embed", "filter.bias"),
        to_muon=CONDITIONAL_NORM,
    ),
    "noise_conditioned_sfno_labels": _Case(
        "NoiseConditionedSFNO",
        dict(_NC_SFNO, pos_embed=False, context_pos_embed_dim=4, label_embed_dim=3),
        raw_matrices=("pos_embed", "filter.bias"),
        labels=True,
        to_muon=CONDITIONAL_NORM,
    ),
    "noise_conditioned_sfno_local_global_norm": _Case(
        "NoiseConditionedSFNO",
        dict(_NC_SFNO, local_blocks=[1], global_layer_norm=True, affine_norms=True),
        raw_matrices=("pos_embed", "filter.bias", "norm.weight", "norm.bias"),
        to_adamw=("norm.weight", "norm.bias"),
        to_muon=CONDITIONAL_NORM,
    ),
    "noise_conditioned_sfno_makani": _Case(
        "NoiseConditionedSFNO",
        dict(_NC_SFNO, filter_type="makani-linear", operator_type="dhconv"),
        raw_matrices=("pos_embed",),
        to_muon=CONDITIONAL_NORM,
    ),
    "modulus_sfno": _Case(
        "SphericalFourierNeuralOperatorNet",
        dict(embed_dim=8, num_layers=2),
        raw_matrices=("pos_embed", "filter.bias"),
    ),
    "makani_sfno": _Case(
        "SFNO-v0.1.0",
        dict(embed_dim=8, num_layers=2, scale_factor=1),
        raw_matrices=("pos_embed",),
    ),
    "local_net": _Case(
        "LocalNet",
        _LOCAL_NET,
        raw_matrices=("pos_embed",),
        to_muon=CONDITIONAL_NORM,
    ),
    "ankur_local_net": _Case(
        "AnkurLocalNet",
        dict(embed_dim=6),
        raw_matrices=(),
        # DISCO convolution with groups=gcd(in_chans, out_chans) > 1
        regrouped=("mlp.0.conv.weight",),
    ),
    "samudra": _Case(
        "Samudra",
        {"ch_width": [8], "dilation": [1], "n_layers": [1]},
        raw_matrices=(),
    ),
    "noise_conditioned_samudra": _Case(
        "Samudra",
        {
            "ch_width": [8],
            "dilation": [1],
            "n_layers": [1],
            "noise_embed_dim": 6,
            "conditioned_blocks": "bottleneck",
        },
        raw_matrices=(),
        to_muon=CONDITIONAL_NORM,
    ),
    "swin_transformer": _Case(
        "SwinTransformer",
        _SWIN,
        raw_matrices=("attn.tau",),
        to_adamw=("attn.tau",),
    ),
    "noise_conditioned_swin_transformer": _Case(
        "NoiseConditionedSwinTransformer",
        dict(_SWIN, noise_embed_dim=8),
        raw_matrices=("attn.tau",),
        to_adamw=("attn.tau",),
        to_muon=CONDITIONAL_NORM,
    ),
    "swin_transformer_adaln": _Case(
        "SwinTransformer",
        dict(_SWIN, embed_dim_scalar=4),
        raw_matrices=("attn.tau",),
        to_adamw=("attn.tau",),
        labels=True,
    ),
    "land_net": _Case(
        "LandNet",
        dict(hidden_dims=[8], network_type="MLP", use_positional_embedding=True),
        raw_matrices=("pos_embed",),
    ),
    "healpix_unet": _Case("HEALPixUNet", {}, raw_matrices=(), build=_healpix_unet),
    "fcn3": _Case(
        "FCN3",
        {},
        raw_matrices=(),
        # vector matrices: the depthwise 1x1 layer_scale conv is (1, 1)
        # matrices, and the DISCO decoders here have groups == out_chans, so
        # one row per group
        to_adamw=(
            "layer_scale.weight",
            "atmo_decoder.conv.weight",
            "surf_decoder.conv.weight",
        ),
        # grouped DISCO encoder
        regrouped=("aux_encoder.conv.weight",),
        build=_fcn3,
    ),
    "downscaling_song_unet": _Case(
        "UNetDiffusionSong",
        _UNET,
        raw_matrices=(),
        build=lambda: _downscaling_unet(UNetDiffusionSong(**_UNET)),
    ),
    "downscaling_song_unet_v2": _Case(
        "UNetDiffusionSongv2",
        _UNET,
        raw_matrices=(),
        build=lambda: _downscaling_unet(
            UNetDiffusionSongv2(**_UNET, use_apex_gn=False)
        ),
    ),
}


def _build(case: _Case) -> nn.Module:
    if case.build is not None:
        return case.build()
    labels = {"a", "b"} if case.labels else set()
    dataset_info = _dataset_info(labels)
    selector = ModuleSelector(
        type=case.type, config=case.config, conditional=case.labels
    )
    return selector.build(3, 3, dataset_info).torch_module


def _matching(names, patterns: tuple[str, ...]) -> set[str]:
    return {name for name in names if any(p in name for p in patterns)}


def _groups(
    module: nn.Module, adamw_names: tuple[str, ...], muon_weight_groups: dict[int, int]
) -> dict[str, str]:
    named_parameters = [(f"0.{n}", p) for n, p in module.named_parameters()]
    muon, spectral, adamw = _split_muon_parameters(
        named_parameters, adamw_names, muon_weight_groups
    )
    group = {}
    for params, label in [(muon, "muon"), (spectral, "spectral"), (adamw, "adamw")]:
        group.update({id(p): label for p in params})
    return {name: group[id(p)] for name, p in named_parameters}


def _former_groups(module: nn.Module, adamw_names: tuple[str, ...]) -> dict[str, str]:
    """The former rule: adamw_names to AdamW, then spectral filter weights to
    spectral Muon, other ndim >= 2 parameters to Muon, the rest to AdamW."""
    group = {}
    for n, p in module.named_parameters():
        name = f"0.{n}"
        if any(pattern in name for pattern in adamw_names):
            group[name] = "adamw"
        elif isinstance(p, SpectralFilterParameter):
            group[name] = "spectral"
        else:
            group[name] = "muon" if p.ndim >= 2 else "adamw"
    return group


@pytest.mark.parametrize("name", list(CASES))
def test_raw_matrices_are_known(name: str):
    """Every ndim >= 2 parameter is a layer weight, a MuonWeightParameter, a
    spectral filter weight, or an expected raw matrix."""
    case = CASES[name]
    module = _build(case)
    layer_weights = {
        id(m.weight)
        for m in module.modules()
        if isinstance(m, (nn.Linear, *_GROUPED_LAYER_TYPES))
    }
    raw = {
        name
        for name, p in module.named_parameters()
        if p.ndim >= 2
        and id(p) not in layer_weights
        and not isinstance(p, SpectralFilterParameter | MuonWeightParameter)
    }
    assert raw == _matching(raw, case.raw_matrices)
    for pattern in case.raw_matrices:
        assert _matching(raw, (pattern,)), f"{pattern!r} matched no raw matrix"


@pytest.mark.parametrize("name", list(CASES))
def test_split_matches_former_rule_with_standard_adamw_names(name: str):
    """With no adamw_names, parameters are grouped as the former ndim >= 2
    rule grouped them with the standard adamw_names, except the known
    changes and per-group orthogonalization of grouped weights."""
    case = CASES[name]
    module = _build(case)
    names = [f"0.{n}" for n, _ in module.named_parameters()]
    standard = tuple(p for p in STANDARD_ADAMW_NAMES if _matching(names, (p,)))
    weight_groups = _muon_weight_groups([module])
    new = _groups(module, (), weight_groups)
    old = _former_groups(module, standard)
    changed = {n for n in names if new[n] != old[n]}
    to_adamw = {n for n in changed if new[n] == "adamw"}
    assert to_adamw == _matching(names, case.to_adamw)
    assert all(old[n] == "muon" for n in to_adamw)
    assert changed - to_adamw == _matching(names, case.to_muon)
    assert all(old[n] == "adamw" for n in changed - to_adamw)
    regrouped = {
        f"0.{n}"
        for n, p in module.named_parameters()
        if weight_groups.get(id(p), 1) > 1 and new[f"0.{n}"] == "muon"
    }
    assert regrouped == _matching(names, case.regrouped)
