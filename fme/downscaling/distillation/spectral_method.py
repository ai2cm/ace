# SPDX-FileCopyrightText: Copyright (c) 2026 Allen Institute for AI
# SPDX-License-Identifier: Apache-2.0
"""ACE-side f-distill method with an auxiliary spectral-matching loss.

Rather than modify the pinned upstream FastGen submodule, we subclass
``FdistillModel`` and add a band-weighted, per-variable spectral term to the
generator objective. The subclass is selected by pointing ``config.model_class``
at it from the distillation entry point (``fastgen_train.py``); the loss module
and its weight are attached after instantiation via :meth:`set_spectral_loss`.

The spectral term matches the student's zonal power spectrum to that of the
teacher's clean EDM *sample* (``data["real"]``) -- NOT the teacher's x0
*prediction* ``teacher_x0``, which is a conditional mean and hence too smooth.
Both operands live in the same network-output space at the point they are
compared, so the residual/denormalization bookkeeping that the full-field
generation path needs does not apply here.

See ``fme/downscaling/distillation/specs/11-spectral-matching-loss.md``.
"""

from __future__ import annotations

from typing import Any

import torch

# FastGen is an optional, deferred dependency (see spec 01). Importing this
# module requires it, so it is only imported from within the entry point after
# the FastGen availability check, exactly like fastgen_teacher.
from fastgen.methods.distribution_matching.f_distill import FdistillModel

from fme.downscaling.spectral_loss import SpectralMatchingLoss


class AceFdistillModel(FdistillModel):
    """``FdistillModel`` plus an optional auxiliary spectral-matching loss.

    Behaves identically to the parent until :meth:`set_spectral_loss` is called;
    thereafter the generator loss gains ``weight * spectral_loss(gen_data,
    teacher_sample)`` where ``teacher_sample`` is the clean EDM target
    ``data["real"]``.
    """

    def set_spectral_loss(
        self, spectral_loss: SpectralMatchingLoss, weight: float
    ) -> None:
        # Stored inside a tuple so ``nn.Module.__setattr__`` does not register
        # it as a submodule: the loss carries no trainable parameters and must
        # stay out of the optimizer, DDP parameter list, and state_dict.
        if self.config.student_generation != "x0":
            raise ValueError(
                "The spectral loss compares clean student samples; it needs "
                "student_generation='x0'."
            )
        self._ace_spectral = (spectral_loss.to(self.device), float(weight))

    def _student_update_step(self, inputs: Any, data: dict[str, Any]):
        # FastGen's distribution-matching hook does not receive the batch, so
        # hold the spectral target for the duration of this update.
        self._ace_spectral_target = data.get("real")
        try:
            return super()._student_update_step(inputs, data)
        finally:
            self._ace_spectral_target = None

    def _compute_distribution_matching_loss(
        self,
        gen_data: torch.Tensor,
        teacher_x0: torch.Tensor,
        fake_score_x0: torch.Tensor,
        fake_logits: torch.Tensor | None,
        t: torch.Tensor,
        loss_scale: torch.Tensor | None = None,
        gen_x0: torch.Tensor | None = None,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        loss_map, loss = super()._compute_distribution_matching_loss(
            gen_data,
            teacher_x0,
            fake_score_x0,
            fake_logits,
            t,
            loss_scale=loss_scale,
            gen_x0=gen_x0,
        )
        spectral = getattr(self, "_ace_spectral", None)
        if spectral is None or spectral[1] == 0.0:
            return loss_map, loss
        spectral_loss_module, spectral_weight = spectral
        real_data = self._ace_spectral_target
        if real_data is None:
            raise ValueError("The spectral loss needs the teacher sample data['real'].")

        # Spectral target is the teacher's clean EDM *sample* (data["real"]),
        # NOT teacher_x0. teacher_x0 is the teacher's x0 *prediction*
        # E[x0 | x_t] -- a conditional mean, which is smoother (less
        # high-wavenumber power) than a sample, so matching its spectrum would
        # push the student toward over-smoothing. The clean sample carries the
        # correct ensemble high-k power.
        spectral_loss = spectral_loss_module(gen_data, real_data)
        weighted_spectral_loss = spectral_weight * spectral_loss
        loss_map["spectral_loss"] = spectral_loss
        loss_map["spectral_loss_weighted"] = weighted_spectral_loss
        # FastGen multiplies the returned loss by vsd_loss_weight; divide so the
        # spectral term enters the total with exactly ``spectral_weight``.
        return loss_map, loss + weighted_spectral_loss / self.config.vsd_loss_weight
