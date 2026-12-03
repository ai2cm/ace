# SPDX-FileCopyrightText: Copyright (c) 2026 Allen Institute for AI
# SPDX-License-Identifier: Apache-2.0
"""
SFT (Supervised Fine-Tuning) config for the ACE CONUS 100km→25km distillation spike.

SFT is the sanity-check step: no step reduction, no adversarial loss — just
flow-matching on teacher trajectories.  A decreasing loss and visually plausible
samples at teacher step count confirm the adapter wiring is correct before we
run the more expensive distillation methods.

Gate: student DSM loss decreases; samples generated at the teacher's 18-step
count are visually indistinguishable from teacher samples.

Adapted from:
  fastgen/fastgen/configs/experiments/EDM/config_sft_edm_in64.py
"""

import os

import fastgen.configs.methods.config_sft as config_sft_default
from fastgen.configs.callbacks import EMA_CONST_CALLBACKS
from omegaconf import DictConfig

# Path to the pre-trained ACE teacher checkpoint.
# Override via: config.model.pretrained_model_path = "/path/to/teacher.ckpt"
TEACHER_CKPT_PATH = os.environ.get(
    "ACE_TEACHER_CKPT",
    "",  # must be set before training
)

# Output dimensions: ACE CONUS 100km→25km outputs ~C variables at 512×512
# (coarse 16×16, downscale_factor=32 → fine 512×512).
# Set C_out to the number of output channels from the teacher checkpoint.
C_OUT = int(os.environ.get("ACE_C_OUT", "1"))
H_FINE = int(os.environ.get("ACE_H_FINE", "512"))
W_FINE = int(os.environ.get("ACE_W_FINE", "512"))

# Teacher training-noise parameters.  Defaults match the original
# single-model CONUS teacher, trained with sigma ~ lognormal on
# sigma in [0.002, 150].  The multivariate MoE teachers are trained with
# sigma ~ loguniform on [0.005, 200]; run.sh sets these env vars for
# --moe-teacher runs.
NOISE_DIST = os.environ.get("ACE_NOISE_DIST", "lognormal")
SIGMA_MIN = float(os.environ.get("ACE_SIGMA_MIN", "0.002"))
SIGMA_MAX = float(os.environ.get("ACE_SIGMA_MAX", "150.0"))


def create_config():
    """Return the SFT training config.

    Set ``ACE_TEACHER_CKPT`` in the environment before calling, or update
    ``config.model.pretrained_model_path`` after this call returns.
    To inject a live ``AceDiffusionTeacher`` object, do::

        cfg = create_config()
        cfg.model.net = teacher   # direct assignment, no LazyCall needed
        cfg.model.pretrained_model_path = ""
    """
    config = config_sft_default.create_config()

    # ------------------------------------------------------------------ model
    config.model.input_shape = [C_OUT, H_FINE, W_FINE]
    config.model.precision_amp = "bfloat16"
    config.model.grad_scaler_enabled = False  # bf16 doesn't need grad scaler

    # Noise distribution matching the teacher's training distribution.
    # min_t/max_t truncate the lognormal and parameterize the loguniform;
    # they must span the teacher's full sigma range — the SampleTConfig
    # defaults of [0.002, 80] would otherwise clamp sampling at sigma=80.
    config.model.sample_t_cfg.time_dist_type = NOISE_DIST
    config.model.sample_t_cfg.train_p_mean = -1.2  # lognormal only
    config.model.sample_t_cfg.train_p_std = 1.2  # lognormal only
    config.model.sample_t_cfg.min_t = SIGMA_MIN
    config.model.sample_t_cfg.max_t = SIGMA_MAX

    config.model.pretrained_model_path = TEACHER_CKPT_PATH

    # Optimizer: lower LR for fine-tuning.
    config.model.net_optimizer.optim_type = "adam"
    config.model.net_optimizer.lr = 2e-5
    config.model.net_optimizer.betas = (0.9, 0.999)
    config.model.net_optimizer.weight_decay = 0.0

    # EMA
    config.model.use_ema = ["ema_9999", "ema_99995"]
    config.trainer.callbacks = DictConfig(
        {k: v for k, v in config.trainer.callbacks.items() if not k.startswith("ema")}
    )
    config.trainer.callbacks.update(EMA_CONST_CALLBACKS)

    # Sampling steps used for visualisation during training.
    # Keep at the teacher step count for the SFT sanity check.
    config.model.student_grid_cfg.steps = 18

    # ----------------------------------------------------------------- trainer
    config.trainer.ddp = True
    # TF32 matmuls, as with FastGen v0.1.0's tf32_enabled=True (v0.2.0
    # defaults tf32_matmul to False).
    config.trainer.tf32_matmul = True
    config.trainer.batch_size_global = 32  # start small for GPU budget
    config.trainer.max_iter = 50_000
    config.trainer.save_ckpt_iter = 130
    config.trainer.logging_iter = 130

    config.log_config.group = ""

    return config
