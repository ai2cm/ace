# SPDX-FileCopyrightText: Copyright (c) 2026 Allen Institute for AI
# SPDX-License-Identifier: Apache-2.0
"""End-to-end f-distill training steps through FastGen with an ACE teacher."""

import importlib
import math
import os
import subprocess
import sys

import pytest
import torch
import xarray as xr

import fme.downscaling.distillation.configs.fdistill_kl_spike as fdistill_spike
from fme.core.device import get_device
from fme.downscaling.data import BatchData, BatchedLatLonCoordinates
from fme.downscaling.distillation.fastgen_loader import AceConditionBuilder
from fme.downscaling.distillation.fastgen_teacher import AceDiffusionTeacher
from fme.downscaling.distillation.fastgen_train import (
    _default_output_root_to_agent_dir,
    _instantiate_fastgen_model,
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


def _run_fresh_python(code: str, tf32_override: str) -> subprocess.CompletedProcess:
    # TF32 state is process-wide and seeded from the env var at startup, so
    # each case runs in a fresh interpreter.
    env = {**os.environ, "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE": tf32_override}
    return subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True
    )


def test_tf32_conflict_check_names_the_problem():
    result = _run_fresh_python(
        "import torch\n"
        "from fme.downscaling.distillation.fastgen_train import "
        "_check_tf32_matmul_consistent\n"
        "torch.backends.cuda.matmul.fp32_precision = 'ieee'\n"
        "_check_tf32_matmul_consistent()\n",
        tf32_override="1",
    )
    assert result.returncode != 0
    assert "TF32 matmul settings conflict" in result.stderr


@pytest.mark.parametrize("tf32_override", ["0", "1"])
@pytest.mark.parametrize("tf32_matmul", [False, True])
def test_set_cuda_backend_consistent_for_any_override(tf32_override, tf32_matmul):
    # The real FastGen set_cuda_backend: whatever the Dockerfile's override,
    # the legacy flag must read cleanly and match trainer.tf32_matmul.
    result = _run_fresh_python(
        "import torch\n"
        "import fme.downscaling.distillation.configs.fdistill_kl_spike as spike\n"
        "from fme.downscaling.distillation.fastgen_train import _set_cuda_backend\n"
        "config = spike.create_config()\n"
        f"config.trainer.tf32_matmul = {tf32_matmul}\n"
        "_set_cuda_backend(config)\n"
        "print(torch.backends.cuda.matmul.allow_tf32)\n",
        tf32_override=tf32_override,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip().splitlines()[-1] == str(tf32_matmul)


@pytest.mark.parametrize(
    "spike", ["fdistill_kl_spike", "dmd2_baseline_spike", "scm_spike", "sft_spike"]
)
def test_spikes_keep_fastgen_tf32_matmul_default(spike):
    from fastgen.configs.config import BaseConfig

    module = importlib.import_module(f"fme.downscaling.distillation.configs.{spike}")
    assert (
        module.create_config().trainer.tf32_matmul == BaseConfig().trainer.tf32_matmul
    )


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
                False,  # tf32_matmul: FastGen v0.2.0 default
                trainer.tf32_conv,
                trainer.fp16_reduced_precision_reduction,
            ),
            {"torch_compile_enabled": False},
        )
    ]


@pytest.mark.parametrize(
    "agent_dir, root, expected",
    [
        ("/weka/agents/x/exp", None, "/weka/agents/x/exp"),
        ("/weka/agents/x/exp", "/explicit", "/explicit"),
        (None, None, None),
    ],
)
def test_output_root_defaults_to_agent_output_dir(
    monkeypatch, agent_dir, root, expected
):
    for name, value in [("AGENT_OUTPUT_DIR", agent_dir), ("FASTGEN_OUTPUT_ROOT", root)]:
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    _default_output_root_to_agent_dir()
    assert os.environ.get("FASTGEN_OUTPUT_ROOT") == expected


def test_checkpoint_pruner_keeps_newest(tmp_path, monkeypatch):
    import fastgen.utils.distributed

    from fme.downscaling.distillation.fastgen_train import _CheckpointPruner

    monkeypatch.setattr(fastgen.utils.distributed, "is_rank0", lambda: True)
    for it in (130, 260, 390, 520, 650):
        (tmp_path / f"{it:07d}.pth").write_bytes(b"")
    (tmp_path / "best_student.ckpt").write_bytes(b"")
    _CheckpointPruner(str(tmp_path), max_to_keep=2).on_save_checkpoint_success(
        iteration=650
    )
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "0000520.pth",
        "0000650.pth",
        "best_student.ckpt",
    ]


@pytest.mark.parametrize("value", ["0", "-1"])
def test_keep_checkpoints_must_be_positive(value):
    import argparse

    from fme.downscaling.distillation.fastgen_train import _positive_int

    with pytest.raises(argparse.ArgumentTypeError):
        _positive_int(value)
