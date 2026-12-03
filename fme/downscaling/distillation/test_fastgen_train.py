# SPDX-FileCopyrightText: Copyright (c) 2026 Allen Institute for AI
# SPDX-License-Identifier: Apache-2.0
"""End-to-end f-distill training steps through FastGen with an ACE teacher."""

import math
import os

import torch
import xarray as xr

import fme.downscaling.distillation.configs.fdistill_kl_spike as fdistill_spike
from fme.core.device import get_device
from fme.downscaling.data import BatchData, BatchedLatLonCoordinates
from fme.downscaling.distillation.fastgen_loader import AceConditionBuilder
from fme.downscaling.distillation.fastgen_teacher import AceDiffusionTeacher
from fme.downscaling.distillation.fastgen_train import (
    _instantiate_fastgen_model,
    _save_media_any_channels,
    _set_cuda_backend,
    _set_teacher_as_net,
)
from fme.downscaling.distillation.test_teacher import _build_small_model

_COARSE_SHAPE = (8, 8)
_FINE_SHAPE = (16, 16)


def _make_coarse_batch(batch_size: int) -> BatchData:
    lat_size, lon_size = _COARSE_SHAPE
    # Coarse cell centres covering the fine grid built by _build_small_model.
    lat = torch.arange(lat_size, dtype=torch.float32) * 2 + 1
    lon = torch.arange(lon_size, dtype=torch.float32) * 2 + 1
    return BatchData(
        data={"x": torch.randn(batch_size, lat_size, lon_size, device=get_device())},
        time=xr.DataArray(range(batch_size), dims=["batch"]),
        latlon_coordinates=BatchedLatLonCoordinates(
            lat=lat.unsqueeze(0).expand(batch_size, -1),
            lon=lon.unsqueeze(0).expand(batch_size, -1),
        ),
    )


def _build_fdistill_model(teacher: AceDiffusionTeacher, student_steps: int):
    """Mirror the f-distill wiring of ``fastgen_train.main`` on CPU/GPU."""
    from fastgen.configs.instantiate import LazyCall as L
    from fastgen.networks.discriminators import Discriminator_EDM

    config = fdistill_spike.create_config()
    config.model.device = str(get_device())
    config.model.precision = "float32"
    config.model.input_shape = [1, *_FINE_SHAPE]
    config.model.student_grid_cfg.steps = student_steps
    enc_info = teacher.encoder_feature_info()
    # Finest level: the small test UNet's deeper levels are too small for the
    # discriminator's 4x4 kernels.
    feature_idx = 0
    config.model.discriminator = L(Discriminator_EDM)(
        feature_indices={feature_idx},
        all_res=[res for _, _, res in enc_info],
        in_channels=enc_info[feature_idx][1],
    )
    _set_teacher_as_net(config, teacher)
    return _instantiate_fastgen_model(config)


def test_fdistill_training_steps_with_ace_teacher():
    torch.manual_seed(0)
    ace_model = _build_small_model(
        coarse_shape=_COARSE_SHAPE, fine_shape=_FINE_SHAPE, sigma_max=10.0
    )
    teacher = AceDiffusionTeacher(ace_model)
    model = _build_fdistill_model(teacher, student_steps=2)

    # The student network must sample with the configured grid, not
    # FastGen's 1-step default.
    assert model.net.noise_scheduler.student_grid_cfg.steps == 2

    builder = AceConditionBuilder(ace_model, teacher, teacher_num_steps=2)
    batch = builder.build_fastgen_batch(_make_coarse_batch(batch_size=2))
    assert len(batch["idx"]) == 2

    # Iterations cover the fake-score, discriminator and student updates.
    for iteration in range(4):
        loss_map, _ = model.single_train_step(dict(batch), iteration)
        for name, value in loss_map.items():
            assert math.isfinite(float(value)), (iteration, name)


def test_set_cuda_backend_passes_trainer_settings(monkeypatch):
    import fastgen.utils.scripts

    calls = []
    # Recorded rather than applied: the real call changes process-wide flags.
    monkeypatch.setattr(
        fastgen.utils.scripts,
        "set_cuda_backend",
        lambda *args, **kwargs: calls.append((args, kwargs)),
    )
    config = fdistill_spike.create_config()
    _set_cuda_backend(config)
    trainer = config.trainer
    assert calls == [
        (
            (
                trainer.cudnn.deterministic,
                trainer.cudnn.benchmark,
                True,  # tf32_matmul: v0.1.0's TF32 behaviour, set by the spike
                trainer.tf32_conv,
                trainer.fp16_reduced_precision_reduction,
            ),
            {"torch_compile_enabled": False},
        )
    ]


def test_save_media_handles_non_rgb_channel_counts(tmp_path):
    from fastgen.utils.media_utils import save_media

    wrapped = _save_media_any_channels(save_media)
    for channels in (1, 3, 7):
        images = torch.rand(2, channels, 8, 8) * 2 - 1
        wrapped(images, str(tmp_path / f"c{channels}.png"), always_index=True)
        for i in range(2):
            assert os.path.exists(tmp_path / f"c{channels}_{i:03d}.png")
