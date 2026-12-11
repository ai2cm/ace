"""Muon's parameter selection on every registered architecture used with
Muon: which matrices it leaves to AdamW, and where it differs from the former
rule (every parameter with ndim >= 2 to Muon) with the adamw_names list
configs used to carry."""

import dataclasses
import datetime
from typing import Any

import pytest
import torch
import torch.nn as nn

import fme.ace  # noqa: F401  (registers the architectures)
from fme.core.coordinates import HybridSigmaPressureCoordinate, LatLonCoordinates
from fme.core.dataset_info import DatasetInfo
from fme.core.grouped_weight_parameter import GroupedWeightParameter
from fme.core.optimization import _muon_weight_ids, _split_muon_parameters
from fme.core.registry.module import ModuleSelector
from fme.core.spectral_filter_parameter import SpectralFilterParameter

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

# tau is a raw matrix; the others are zero-initialized projections marked
# AdamW-only
SWIN_CHANGED = (
    "attn.tau",
    "cpb_mlp.2.weight",
    "adaln_scalar.1.weight",
    "adaln_labels.1.weight",
)


@dataclasses.dataclass
class _Case:
    """
    Parameters:
        type: Registered module type.
        config: Module config.
        raw_matrices: Substrings naming every parameter with ndim >= 2 that
            is neither a Linear/Conv weight, a GroupedWeightParameter nor a
            SpectralFilterParameter (all AdamW).
        changed: Substrings naming every parameter whose group with no
            adamw_names differs from its group under the former ndim >= 2
            rule with STANDARD_ADAMW_NAMES (all Muon -> AdamW).
        regrouped: Substrings naming every Muon parameter that Muon now
            orthogonalizes per group (GroupedWeightParameter with groups > 1)
            instead of as one (out_channels, -1) matrix.
        labels: Whether to build with label conditioning.
    """

    type: str
    config: dict[str, Any]
    raw_matrices: tuple[str, ...]
    changed: tuple[str, ...] = ()
    regrouped: tuple[str, ...] = ()
    labels: bool = False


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
    ),
    "noise_conditioned_sfno_labels": _Case(
        "NoiseConditionedSFNO",
        dict(_NC_SFNO, pos_embed=False, context_pos_embed_dim=4, label_embed_dim=3),
        raw_matrices=("pos_embed", "filter.bias"),
        labels=True,
    ),
    "noise_conditioned_sfno_local_global_norm": _Case(
        "NoiseConditionedSFNO",
        dict(_NC_SFNO, local_blocks=[1], global_layer_norm=True, affine_norms=True),
        raw_matrices=("pos_embed", "filter.bias", "norm.weight", "norm.bias"),
        changed=("norm.weight", "norm.bias"),
    ),
    "noise_conditioned_sfno_makani": _Case(
        "NoiseConditionedSFNO",
        dict(_NC_SFNO, filter_type="makani-linear", operator_type="dhconv"),
        raw_matrices=("pos_embed",),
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
    ),
    "swin_transformer": _Case(
        "SwinTransformer",
        _SWIN,
        raw_matrices=("attn.tau",),
        # tau is raw; cpb_mlp.2 and adaln_*.1 are marked zero-initialized
        changed=SWIN_CHANGED,
    ),
    "noise_conditioned_swin_transformer": _Case(
        "NoiseConditionedSwinTransformer",
        dict(_SWIN, noise_embed_dim=8),
        raw_matrices=("attn.tau",),
        # tau is raw; cpb_mlp.2 and adaln_*.1 are marked zero-initialized
        changed=SWIN_CHANGED,
    ),
    "swin_transformer_adaln": _Case(
        "SwinTransformer",
        dict(_SWIN, embed_dim_scalar=4),
        raw_matrices=("attn.tau",),
        changed=SWIN_CHANGED,
        labels=True,
    ),
    "land_net": _Case(
        "LandNet",
        dict(hidden_dims=[8], network_type="MLP", use_positional_embedding=True),
        raw_matrices=("pos_embed",),
    ),
}


def _build(case: _Case) -> nn.Module:
    labels = {"a", "b"} if case.labels else set()
    dataset_info = DatasetInfo(
        horizontal_coordinates=LatLonCoordinates(
            lat=torch.linspace(-80, 80, 16), lon=torch.linspace(0, 350, 32)
        ),
        vertical_coordinate=HybridSigmaPressureCoordinate(
            ak=torch.arange(7), bk=torch.arange(7)
        ),
        timestep=datetime.timedelta(hours=6),
        all_labels=labels,
    )
    selector = ModuleSelector(
        type=case.type, config=case.config, conditional=case.labels
    )
    return selector.build(3, 3, dataset_info).torch_module


def _matching(names, patterns: tuple[str, ...]) -> set[str]:
    return {name for name in names if any(p in name for p in patterns)}


def _groups(
    module: nn.Module, adamw_names: tuple[str, ...], muon_weight_ids: set[int]
) -> dict[str, str]:
    named_parameters = [(f"0.{n}", p) for n, p in module.named_parameters()]
    muon, spectral, adamw = _split_muon_parameters(
        named_parameters, adamw_names, muon_weight_ids
    )
    group = {}
    for params, label in [(muon, "muon"), (spectral, "spectral"), (adamw, "adamw")]:
        group.update({id(p): label for p in params})
    return {name: group[id(p)] for name, p in named_parameters}


@pytest.mark.parametrize("name", list(CASES))
def test_raw_matrices_are_known(name: str):
    """Every ndim >= 2 parameter is a Linear/Conv weight, a grouped or spectral
    filter weight, or an expected raw matrix."""
    case = CASES[name]
    module = _build(case)
    layer_weights = {
        id(m.weight)
        for m in module.modules()
        if isinstance(m, nn.Linear | nn.Conv1d | nn.Conv2d | nn.Conv3d)
    }
    raw = {
        name
        for name, p in module.named_parameters()
        if p.ndim >= 2
        and id(p) not in layer_weights
        and not isinstance(p, SpectralFilterParameter | GroupedWeightParameter)
    }
    assert raw == _matching(raw, case.raw_matrices)
    for pattern in case.raw_matrices:
        assert _matching(raw, (pattern,)), f"{pattern!r} matched no raw matrix"


@pytest.mark.parametrize("name", list(CASES))
def test_split_matches_former_rule_with_standard_adamw_names(name: str):
    """With no adamw_names, parameters are grouped as the former ndim >= 2
    rule grouped them with the standard adamw_names, except the known
    changes (Muon -> AdamW) and per-group orthogonalization of grouped
    weights."""
    case = CASES[name]
    module = _build(case)
    names = [f"0.{n}" for n, _ in module.named_parameters()]
    standard = tuple(p for p in STANDARD_ADAMW_NAMES if _matching(names, (p,)))
    new = _groups(module, (), _muon_weight_ids([module]))
    old = _groups(module, standard, {id(p) for p in module.parameters() if p.ndim >= 2})
    changed = {n for n in names if new[n] != old[n]}
    assert changed == _matching(names, case.changed)
    assert all(old[n] == "muon" and new[n] == "adamw" for n in changed)
    regrouped = {
        f"0.{n}"
        for n, p in module.named_parameters()
        if isinstance(p, GroupedWeightParameter) and p.groups > 1
    }
    assert regrouped == _matching(names, case.regrouped)
    assert all(new[n] == "muon" for n in regrouped)
