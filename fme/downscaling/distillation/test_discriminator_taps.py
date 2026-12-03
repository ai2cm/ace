# SPDX-FileCopyrightText: Copyright (c) 2026 Allen Institute for AI
# SPDX-License-Identifier: Apache-2.0
"""Tests for resolution-based discriminator taps (``--disc-feature-res``)."""

import argparse
import sys

import pytest
import torch

from fme.downscaling.distillation.discriminator_taps import (
    discriminator_edm_kwargs,
    parse_feature_resolutions,
    resolve_discriminator_taps,
)
from fme.downscaling.distillation.fastgen_teacher import AceDiffusionTeacher
from fme.downscaling.distillation.fastgen_train import _parse_args
from fme.downscaling.distillation.test_teacher import _build_small_model

# PRATEsfc-teacher-like encoder: finest to coarsest, mixed channel counts.
_ENC_INFO = [
    ("512x512_block1", 128, 512),
    ("256x256_block1", 256, 256),
    ("128x128_block1", 256, 128),
    ("64x64_block1", 256, 64),
    ("32x32_block1", 128, 32),
    ("16x16_block1", 128, 16),
    ("8x8_block1", 128, 8),
]


@pytest.mark.parametrize(
    "value, expected",
    [
        ("32,64", [32, 64]),
        (" 32 , 64 ", [32, 64]),
        ("16", [16]),
        ("", None),
        ("  ", None),
    ],
)
def test_parse_feature_resolutions(value, expected):
    assert parse_feature_resolutions(value) == expected


@pytest.mark.parametrize("value", ["32,", "32,,64", "32x32", "a,b"])
def test_parse_feature_resolutions_rejects_malformed(value):
    with pytest.raises(argparse.ArgumentTypeError):
        parse_feature_resolutions(value)


@pytest.mark.parametrize("resolutions", [[32, 64], [64, 32]])
def test_resolve_taps_orders_finest_to_coarsest(resolutions):
    feature_indices, in_channels = resolve_discriminator_taps(_ENC_INFO, resolutions)
    assert feature_indices == [3, 4]  # 64² then 32²
    assert in_channels == [256, 128]


def test_resolve_taps_single_level_bottleneck():
    assert resolve_discriminator_taps(_ENC_INFO, [8]) == ([6], [128])


def test_resolve_taps_missing_resolution_lists_available():
    with pytest.raises(ValueError, match=r"\[48\].*\[512, 256, 128, 64, 32, 16, 8\]"):
        resolve_discriminator_taps(_ENC_INFO, [64, 48])


def test_resolve_taps_duplicate_resolution():
    with pytest.raises(ValueError, match=r"Duplicate.*\[64\].*available"):
        resolve_discriminator_taps(_ENC_INFO, [64, 32, 64])


def test_resolve_taps_empty():
    with pytest.raises(ValueError, match="available"):
        resolve_discriminator_taps(_ENC_INFO, [])


def test_discriminator_edm_kwargs_per_level_channels():
    kwargs = discriminator_edm_kwargs(_ENC_INFO, [32, 128])
    assert kwargs == {
        "feature_indices": {2, 4},
        "all_res": [512, 256, 128, 64, 32, 16, 8],
        "in_channels": [128, 256, 256, 256, 128, 128, 128],
    }


def test_multi_level_discriminator_forward_with_differing_channels():
    """Two taps with different channel counts: heads get correctly sized
    features from the teacher, and the forward pass yields one logit per head.
    """
    pytest.importorskip("fastgen")
    from fastgen.networks.discriminators import Discriminator_EDM

    H = W = 32
    teacher = AceDiffusionTeacher(
        _build_small_model(coarse_shape=(H // 2, W // 2), fine_shape=(H, W))
    )
    enc_info = teacher.encoder_feature_info()
    resolutions = [enc_info[1][2], enc_info[0][2]]  # coarser listed first
    _, tapped_channels = resolve_discriminator_taps(enc_info, resolutions)
    assert len(set(tapped_channels)) == 2, enc_info  # test needs mixed channels

    kwargs = discriminator_edm_kwargs(enc_info, resolutions)
    disc = Discriminator_EDM(**kwargs)
    assert len(disc.discriminator_heads) == 2
    assert disc.in_channels == tapped_channels

    B = 2
    feats = teacher(
        torch.randn(B, 1, H, W),
        torch.full((B,), 0.5),
        condition=torch.randn(B, 1, H, W),
        feature_indices=disc.feature_indices,
        return_features_early=True,
    )
    assert [f.shape[1] for f in feats] == tapped_channels
    logits = disc(feats)
    assert logits.shape == (B, 2)


def _parse(monkeypatch, argv, env):
    for name in ("ACE_DISC_FEATURE_RES", "ACE_DISC_FEATURE_DEPTH"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("ACE_TEACHER_MOE_CKPT", raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    base_argv = ["fastgen_train", "--config", "c.py", "--data-yaml", "d.yaml"]
    monkeypatch.setattr(sys, "argv", base_argv + argv)
    return _parse_args()


def test_parse_args_default_taps_unset(monkeypatch):
    args = _parse(monkeypatch, [], {})
    assert args.disc_feature_res is None
    assert args.disc_feature_depth is None


def test_parse_args_feature_res_from_env_and_cli(monkeypatch):
    args = _parse(monkeypatch, [], {"ACE_DISC_FEATURE_RES": "32,64"})
    assert args.disc_feature_res == [32, 64]
    args = _parse(monkeypatch, ["--disc-feature-res", "16"], {})
    assert args.disc_feature_res == [16]


def test_parse_args_depth_from_env(monkeypatch):
    args = _parse(monkeypatch, [], {"ACE_DISC_FEATURE_DEPTH": "2"})
    assert args.disc_feature_depth == 2
    assert args.disc_feature_res is None


@pytest.mark.parametrize(
    "argv, env",
    [
        (["--disc-feature-res", "32", "--disc-feature-depth", "1"], {}),
        ([], {"ACE_DISC_FEATURE_RES": "32", "ACE_DISC_FEATURE_DEPTH": "0"}),
        (["--disc-feature-res", "32"], {"ACE_DISC_FEATURE_DEPTH": "1"}),
    ],
)
def test_parse_args_feature_res_and_depth_mutually_exclusive(
    monkeypatch, capsys, argv, env
):
    with pytest.raises(SystemExit):
        _parse(monkeypatch, argv, env)
    assert "mutually exclusive" in capsys.readouterr().err


def test_parse_args_feature_res_refuses_moe_teacher(monkeypatch, capsys):
    with pytest.raises(SystemExit):
        _parse(
            monkeypatch,
            ["--teacher-moe-checkpoint", "moe.ckpt", "--disc-feature-res", "32"],
            {},
        )
    assert "single-model teacher only" in capsys.readouterr().err


def test_parse_args_depth_allowed_with_moe_teacher(monkeypatch):
    args = _parse(
        monkeypatch,
        ["--teacher-moe-checkpoint", "moe.ckpt", "--disc-feature-depth", "1"],
        {},
    )
    assert args.disc_feature_depth == 1
