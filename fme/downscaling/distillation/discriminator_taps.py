# SPDX-FileCopyrightText: Copyright (c) 2026 Allen Institute for AI
# SPDX-License-Identifier: Apache-2.0
"""Map requested encoder resolutions to FastGen discriminator taps.

The GAN discriminator is a set of conv heads on the frozen teacher's encoder
features. ``AceDiffusionTeacher.encoder_feature_info()`` lists the encoder
levels as ``(block_key, out_channels, resolution)``, finest to coarsest, and a
level's position in that list is its FastGen ``feature_index``. The teacher
returns captured features in ascending index order, which is also the order in
which FastGen v0.2.0 ``Discriminator_EDM`` builds its heads, so each head gets
the feature map of the level it was sized for.

Resolutions are the encoder level labels (the ``{res}x{res}`` prefix of the
SongUNet block key), which SongUNet derives from the patch height. FastGen's
heads check them against the feature width, so, like ``--disc-feature-depth``,
this assumes square fine patches.

This module does not import FastGen, so it can be tested without it.
"""

import argparse
from collections.abc import Sequence
from typing import Any

EncoderFeatureInfo = Sequence[tuple[str, int, int]]


def parse_feature_resolutions(value: str) -> list[int] | None:
    """Parse a comma-separated list of resolutions, e.g. ``"32,64"``.

    An empty or blank string means "not set" and returns ``None``. Used as an
    argparse ``type``, so errors are raised as ``argparse.ArgumentTypeError``.
    """
    if value.strip() == "":
        return None
    parts = [p.strip() for p in value.split(",")]
    if any(p == "" for p in parts):
        raise argparse.ArgumentTypeError(
            f"empty entry in resolution list {value!r}; expected e.g. '32,64'"
        )
    try:
        return [int(p) for p in parts]
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"resolution list {value!r} must be comma-separated integers, "
            "e.g. '32,64'"
        ) from None


def resolve_discriminator_taps(
    enc_info: EncoderFeatureInfo, resolutions: Sequence[int]
) -> tuple[list[int], list[int]]:
    """Map encoder resolutions to discriminator feature indices.

    Args:
        enc_info: ``(block_key, out_channels, resolution)`` per encoder level,
            finest to coarsest, as returned by
            ``AceDiffusionTeacher.encoder_feature_info()``.
        resolutions: Encoder resolutions to tap, in any order.

    Returns:
        ``(feature_indices, in_channels)``: the tapped levels' indices into
        ``enc_info`` in ascending order (finest to coarsest), and each tapped
        level's channel count in the same order.

    Raises:
        ValueError: if ``resolutions`` is empty, contains a duplicate, or
            names a resolution that is not an encoder level. The message lists
            the available resolutions.
    """
    available = [res for _, _, res in enc_info]
    if len(resolutions) == 0:
        raise ValueError(
            f"No discriminator resolutions requested; available encoder "
            f"resolutions (finest to coarsest): {available}"
        )
    duplicates = sorted({r for r in resolutions if list(resolutions).count(r) > 1})
    if duplicates:
        raise ValueError(
            f"Duplicate discriminator resolution(s) {duplicates} in "
            f"{list(resolutions)}; available encoder resolutions "
            f"(finest to coarsest): {available}"
        )
    missing = [r for r in resolutions if r not in available]
    if missing:
        raise ValueError(
            f"Discriminator resolution(s) {missing} are not encoder levels of "
            f"the teacher; available encoder resolutions "
            f"(finest to coarsest): {available}"
        )
    feature_indices = sorted(available.index(r) for r in resolutions)
    in_channels = [enc_info[i][1] for i in feature_indices]
    return feature_indices, in_channels


def discriminator_edm_kwargs(
    enc_info: EncoderFeatureInfo, resolutions: Sequence[int]
) -> dict[str, Any]:
    """Keyword arguments for FastGen v0.2.0 ``Discriminator_EDM`` that tap
    the encoder levels at ``resolutions``.

    ``in_channels`` has one width per ``all_res`` entry, as v0.2.0 expects;
    the discriminator keeps the widths of the tapped levels, so levels with
    different channel counts each get a correctly sized head.
    """
    feature_indices, _ = resolve_discriminator_taps(enc_info, resolutions)
    return {
        "feature_indices": set(feature_indices),
        "all_res": [res for _, _, res in enc_info],
        "in_channels": [channels for _, channels, _ in enc_info],
    }
