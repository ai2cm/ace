"""Muon optimizer with an auxiliary AdamW parameter group.

The functional Muon update is copied from PyTorch v2.10.0 [*] so ace needs
neither torch >= 2.9 nor a private torch import. ``torch.optim.Muon`` would
not fit anyway: it rejects ``ndim != 2`` parameters (conv kernels are 4D)
and has no AdamW group. The ``Muon`` class applies the update to
``(shape[0], -1)`` views of each parameter and carries the AdamW group.

[*] https://github.com/pytorch/pytorch/blob/v2.10.0/torch/optim/_muon.py
"""

# The functions marked "copied from PyTorch" below carry this notice:
#
# Copyright (c) 2016-     Facebook, Inc            (Adam Paszke)
# Copyright (c) 2014-     Facebook, Inc            (Soumith Chintala)
# Copyright (c) 2011-2014 Idiap Research Institute (Ronan Collobert)
# Copyright (c) 2012-2014 Deepmind Technologies    (Koray Kavukcuoglu)
# Copyright (c) 2011-2012 NEC Laboratories America (Koray Kavukcuoglu)
# Copyright (c) 2011-2013 NYU                      (Clement Farabet)
# Copyright (c) 2006-2010 NEC Laboratories America (Ronan Collobert, Leon Bottou, Iain Melvin, Jason Weston)  # noqa: E501
# Copyright (c) 2006      Idiap Research Institute (Samy Bengio)
# Copyright (c) 2001-2004 Idiap Research Institute (Ronan Collobert, Samy Bengio, Johnny Mariethoz)  # noqa: E501
#
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright
#    notice, this list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright
#    notice, this list of conditions and the following disclaimer in the
#    documentation and/or other materials provided with the distribution.
#
# 3. Neither the names of Facebook, Deepmind Technologies, NYU, NEC Laboratories
#    America and IDIAP Research Institute nor the names of its contributors may
#    be used to endorse or promote products derived from this software without
#    specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
# ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
# LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
# CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
# SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
# INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
# CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
# ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
# POSSIBILITY OF SUCH DAMAGE.

import math
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, NamedTuple

import torch

from fme.core.muon_weight_parameter import MuonWeightParameter
from fme.core.spectral_filter_parameter import SpectralFilterParameter

_MUON_FLAG = "use_muon"
_MATRIX_VIEWS = "matrix_views"
_SPECTRAL_FLAG = "spectral"
ADJUST_LR_FNS = (None, "original", "match_rms_adamw")


# Copied from PyTorch (torch/optim/_muon.py, v2.10.0).
# Constants from Keller Jordan's Muon post: https://kellerjordan.github.io/posts/muon/
EPS = 1e-7
DEFAULT_A = 3.4445
DEFAULT_B = -4.7750
DEFAULT_C = 2.0315
DEFAULT_NS_STEPS = 5


def _zeropower_via_newtonschulz(
    grad: torch.Tensor,
    ns_coefficients: tuple[float, float, float],
    ns_steps: int,
    eps: float,
) -> torch.Tensor:
    """Copied from PyTorch (torch/optim/_muon.py, v2.10.0): approximate
    orthogonalization of a matrix by a quintic Newton-Schulz iteration.
    """
    if ns_steps >= 100:
        raise ValueError(
            "Number of steps must be less than 100 for computational efficiency"
        )
    if len(grad.shape) != 2:
        raise ValueError("Input tensor gradient must be a 2D matrix")
    if len(ns_coefficients) != 3:
        raise ValueError("Coefficients must be a tuple of exactly 3 values")
    a, b, c = ns_coefficients
    ortho_grad = grad.bfloat16()
    if grad.size(0) > grad.size(1):
        ortho_grad = ortho_grad.T
    # Ensure spectral norm is at most 1
    ortho_grad.div_(ortho_grad.norm().clamp(min=eps))
    # Perform the NS iterations
    for _ in range(ns_steps):
        gram_matrix = ortho_grad @ ortho_grad.T
        gram_update = torch.addmm(
            gram_matrix, gram_matrix, gram_matrix, beta=b, alpha=c
        )
        ortho_grad = torch.addmm(ortho_grad, gram_update, ortho_grad, beta=a)

    if grad.size(0) > grad.size(1):
        ortho_grad = ortho_grad.T
    return ortho_grad


def _zeropower_via_newtonschulz_complex(
    grad: torch.Tensor,
    ns_coefficients: tuple[float, float, float],
    ns_steps: int,
    eps: float,
) -> torch.Tensor:
    """Batched complex orthogonalization via Newton-Schulz iteration.

    Extends :func:`_zeropower_via_newtonschulz` to complex matrices: for each
    matrix in the batch, converges to UV^H (the unitary factor from the SVD).
    Uses Hermitian conjugate (.mH) in place of transpose.

    Args:
        grad: Complex tensor of shape ``(batch, M, N)``.
        ns_coefficients: ``(a, b, c)`` polynomial coefficients.
        ns_steps: Number of Newton-Schulz iterations.
        eps: Epsilon for norm clamping.

    Returns:
        Complex tensor of the same shape, approximately unitary per slice.
    """
    if ns_steps >= 100:
        raise ValueError(
            "Number of steps must be less than 100 for computational efficiency"
        )
    if grad.ndim != 3 or not grad.is_complex():
        raise ValueError("Input must be a 3D complex tensor (batch, M, N)")
    a, b, c = ns_coefficients
    X = grad.to(torch.complex64)
    transposed = X.size(-2) > X.size(-1)
    if transposed:
        X = X.mH
    norms = torch.linalg.norm(X, dim=(-2, -1), keepdim=True).real.clamp(min=eps)
    X = X / norms
    for _ in range(ns_steps):
        A = X @ X.mH
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        # resolve the lazy conjugate so callers can view_as_real the result
        X = X.mH.resolve_conj()
    return X


def _adjust_lr(lr: float, adjust_lr_fn: str | None, param_shape: torch.Size) -> float:
    """Copied from PyTorch (torch/optim/_muon.py, v2.10.0)."""
    A, B = param_shape[:2]

    if adjust_lr_fn is None or adjust_lr_fn == "original":
        adjusted_ratio = math.sqrt(max(1, A / B))
    elif adjust_lr_fn == "match_rms_adamw":
        adjusted_ratio = 0.2 * math.sqrt(max(A, B))
    else:
        adjusted_ratio = 1.0
    return lr * adjusted_ratio


def muon(
    params: list[torch.Tensor],
    grads: list[torch.Tensor],
    muon_momentum_bufs: list[torch.Tensor],
    *,
    lr: float,
    weight_decay: float,
    momentum: float,
    nesterov: bool,
    ns_coefficients: tuple[float, float, float],
    ns_steps: int,
    eps: float,
    adjust_lr_fn: str | None,
) -> None:
    """Copied from PyTorch (``_single_tensor_muon`` in torch/optim/_muon.py,
    v2.10.0), minus its complex-parameter and tensor-``lr`` handling.
    """
    for i, param in enumerate(params):
        grad = grads[i]
        if grad.ndim != 2:
            raise ValueError("Param gradient must be a 2D matrix")

        buf = muon_momentum_bufs[i]
        buf.lerp_(grad, 1 - momentum)
        update = grad.lerp(buf, momentum) if nesterov else buf

        update = _zeropower_via_newtonschulz(update, ns_coefficients, ns_steps, eps)

        adjusted_lr = _adjust_lr(lr, adjust_lr_fn, param.shape)

        param.mul_(1 - lr * weight_decay)
        param.add_(update, alpha=-adjusted_lr)


def spectral_muon(
    params: list[SpectralFilterParameter],
    grads: list[torch.Tensor],
    momentum_bufs: list[torch.Tensor],
    *,
    lr: float,
    weight_decay: float,
    momentum: float,
    nesterov: bool,
    ns_coefficients: tuple[float, float, float],
    ns_steps: int,
    eps: float,
    adjust_lr_fn: str | None,
) -> None:
    """Muon update for spectral filter weights.

    Each parameter holds one complex ``(C_out, C_in)`` matrix per spectral
    mode, laid out as its :class:`SpectralFilterParameter` ``out_dim`` and
    ``in_dim`` describe. The update orthogonalizes each matrix independently
    via the complex Newton-Schulz iteration.

    With ``adjust_lr_fn="match_rms_adamw"`` the step is scaled by an extra
    ``sqrt(2)``: a semi-unitary complex matrix has entries of mean squared
    modulus ``1 / max(C_out, C_in)``, split evenly between the real and
    imaginary parts, so without it each real component of the update (the
    unit AdamW normalizes, for complex parameters too) would be
    ``1 / sqrt(2)`` of the RMS the rule targets.
    """
    for i, param in enumerate(params):
        grad = grads[i]
        buf = momentum_bufs[i]
        buf.lerp_(grad, 1 - momentum)
        update = grad.lerp(buf, momentum) if nesterov else buf

        if not update.is_complex():
            update = torch.view_as_complex(update.contiguous())
        # (..., C_out, C_in): the remaining axes index independent matrices.
        matrices = update.movedim((param.out_dim, param.in_dim), (-2, -1))
        batch_shape = matrices.shape[:-2]
        Co, Ci = matrices.shape[-2:]
        ortho = _zeropower_via_newtonschulz_complex(
            matrices.reshape(-1, Co, Ci), ns_coefficients, ns_steps, eps
        )
        ortho = ortho.reshape(*batch_shape, Co, Ci).movedim(
            (-2, -1), (param.out_dim, param.in_dim)
        )
        if not param.is_complex():
            ortho = torch.view_as_real(ortho)

        adjusted_lr = _adjust_lr(lr, adjust_lr_fn, torch.Size([Co, Ci]))
        if adjust_lr_fn == "match_rms_adamw":
            adjusted_lr *= math.sqrt(2.0)
        param.mul_(1 - lr * weight_decay)
        param.add_(ortho.to(param.dtype), alpha=-adjusted_lr)


class MatrixView(NamedTuple):
    """How Muon views a parameter as a batch of matrices.

    The parameter is reshaped to ``shape``; its axes ``rows`` form each
    matrix's rows and its axes ``cols`` its columns, and every other axis
    indexes independent matrices.
    """

    shape: tuple[int, ...]
    rows: tuple[int, ...]
    cols: tuple[int, ...]


def folded_groups_view(shape: Sequence[int], groups: int = 1) -> MatrixView:
    """View of a layer weight whose axis 0 holds ``groups`` contiguous blocks,
    each acting only on its own group's inputs (e.g. a grouped convolution's
    ``(out_channels, in_channels // groups, ...)`` weight): one
    ``(shape[0] // groups, prod(shape[1:]))`` matrix per block. With
    ``groups=1`` this is the usual ``(shape[0], -1)`` flattening.
    """
    if groups < 1 or shape[0] % groups != 0:
        raise ValueError(
            f"groups={groups} must be positive and divide the first dimension "
            f"of shape {tuple(shape)}."
        )
    if groups == 1:
        return MatrixView(tuple(shape), (0,), tuple(range(1, len(shape))))
    return MatrixView(
        (groups, shape[0] // groups, *shape[1:]),
        (1,),
        tuple(range(2, len(shape) + 1)),
    )


def _default_view(param: torch.Tensor) -> MatrixView:
    if isinstance(param, MuonWeightParameter):
        return MatrixView(tuple(param.shape), param.row_dims, param.col_dims)
    return folded_groups_view(param.shape)


def _check_view(param: torch.Tensor, view: MatrixView) -> None:
    ndim = len(view.shape)
    dims = view.rows + view.cols
    if (
        math.prod(view.shape) != param.numel()
        or len(view.rows) == 0
        or len(view.cols) == 0
        or len(set(dims)) != len(dims)
        or not all(0 <= d < ndim for d in dims)
    ):
        raise ValueError(
            f"Invalid Muon matrix view {view} for a parameter of shape "
            f"{tuple(param.shape)}: the shape must have as many elements as "
            "the parameter, and rows and cols must be non-empty, distinct "
            "axes of it."
        )


def _layout(view: MatrixView) -> tuple[tuple[int, ...], tuple[int, int, int]]:
    """The axis order (batch, rows, cols) of ``view.shape`` and the
    ``(batch, rows, cols)`` sizes of the matrix batch.
    """
    used = view.rows + view.cols
    batch = tuple(d for d in range(len(view.shape)) if d not in used)
    order = batch + view.rows + view.cols
    b, r, c = (
        math.prod(view.shape[d] for d in dims) for dims in (batch, view.rows, view.cols)
    )
    return order, (b, r, c)


def _as_matrices(t: torch.Tensor, view: MatrixView) -> tuple[torch.Tensor, bool]:
    """Return ``t`` as a ``(batch, rows, cols)`` tensor and whether it is a
    copy that must be written back (with :func:`_write_back`) after an
    in-place update.
    """
    order, sizes = _layout(view)
    matrices = t.reshape(view.shape).permute(order).reshape(sizes)
    # reshape copies only when it must; a view (also of a non-contiguous t,
    # e.g. when the permuted axes have size 1) already writes through to t,
    # and copying it back onto t would be an overlapping copy.
    is_copy = matrices.untyped_storage().data_ptr() != t.untyped_storage().data_ptr()
    return matrices, is_copy


def _write_back(t: torch.Tensor, matrices: torch.Tensor, view: MatrixView) -> None:
    """Copy a ``(batch, rows, cols)`` tensor from :func:`_as_matrices` into
    ``t``.
    """
    order, _ = _layout(view)
    permuted = matrices.reshape([view.shape[d] for d in order])
    inverse = [order.index(d) for d in range(len(order))]
    t.copy_(permuted.permute(inverse).reshape(t.shape))


def adam_update(
    grad: torch.Tensor,
    exp_avg: torch.Tensor,
    exp_avg_sq: torch.Tensor,
    step: int,
    betas: tuple[float, float],
    eps: float,
) -> torch.Tensor:
    """Update the Adam moments in place and return the bias-corrected update.

    From Keller Jordan's Muon reference implementation
    (https://github.com/KellerJordan/Muon, ``muon.py``; MIT License,
    Copyright (c) 2024 Keller Jordan).
    """
    exp_avg.lerp_(grad, 1 - betas[0])
    exp_avg_sq.lerp_(grad.square(), 1 - betas[1])
    exp_avg_c = exp_avg / (1 - betas[0] ** step)
    exp_avg_sq_c = exp_avg_sq / (1 - betas[1] ** step)
    return exp_avg_c / (exp_avg_sq_c.sqrt() + eps)


class Muon(torch.optim.Optimizer):
    """Muon for matrix parameters plus AdamW for the rest.

    Parameter group 0 is the Muon group (its ``lr`` is the Muon learning
    rate); group 1, if ``spectral_params`` is non-empty, is the spectral
    Muon group (per-mode complex orthogonalization for spectral filter
    weights); the last group, if ``adamw_params`` is non-empty, is the
    AdamW group.
    Each group carries a ``use_muon`` flag (True for both Muon groups) and
    a ``spectral`` flag.

    Gradient-norm clipping barely changes the Muon update's size (it is
    orthogonalized), so it matters mainly for the AdamW group.

    ``adjust_lr_fn`` scales the step for each matrix's shape ``(A, B)``:
    ``"original"``/``None`` uses ``lr * sqrt(max(1, A / B))``,
    ``"match_rms_adamw"`` uses ``lr * 0.2 * sqrt(max(A, B))`` (about 10x
    larger for Samudra's conv kernels). Weight decay uses the unadjusted
    ``lr`` in both, so switching needs ``lr`` and ``weight_decay`` retuned.

    Args:
        muon_params: Parameters with ``ndim >= 2`` to update with Muon, each
            viewed as a batch of matrices that are orthogonalized separately
            (see ``muon_views``).
        adamw_params: Parameters to update with AdamW.
        muon_views: The :class:`MatrixView` of each of ``muon_params``, e.g.
            :func:`folded_groups_view` for a grouped convolution's weight. An
            entry of None (or no sequence) means the dims of a
            :class:`MuonWeightParameter`, else the ``(shape[0], -1)``
            flattening.
        spectral_params: Spectral filter weights, each a
            :class:`SpectralFilterParameter`, to update with per-mode
            complex Muon. Shares the Muon group's lr, momentum,
            weight_decay, ns_steps, and adjust_lr_fn.
        lr: Muon learning rate.
        momentum: Muon momentum coefficient.
        nesterov: Whether Muon uses Nesterov momentum.
        weight_decay: Decoupled weight decay for the Muon group.
        ns_steps: Number of Newton-Schulz iterations.
        adjust_lr_fn: Muon step-size adjustment, one of ``None``,
            ``"original"`` (same as ``None``) and ``"match_rms_adamw"``.
        adamw_lr: AdamW group learning rate.
        adamw_betas: AdamW group betas.
        adamw_eps: AdamW group epsilon.
        adamw_weight_decay: Decoupled weight decay for the AdamW group.
    """

    def __init__(
        self,
        muon_params: Iterable[torch.nn.Parameter],
        adamw_params: Iterable[torch.nn.Parameter],
        lr: float,
        momentum: float = 0.95,
        nesterov: bool = True,
        weight_decay: float = 0.0,
        ns_steps: int = DEFAULT_NS_STEPS,
        adjust_lr_fn: str | None = None,
        adamw_lr: float = 3e-4,
        adamw_betas: tuple[float, float] = (0.9, 0.999),
        adamw_eps: float = 1e-8,
        adamw_weight_decay: float = 0.0,
        spectral_params: Iterable[torch.nn.Parameter] = (),
        muon_views: Sequence[MatrixView | None] | None = None,
    ):
        muon_params = list(muon_params)
        if muon_views is None:
            muon_views = [None] * len(muon_params)
        if len(muon_views) != len(muon_params):
            raise ValueError(
                f"Muon got {len(muon_views)} muon_views for "
                f"{len(muon_params)} muon_params."
            )
        views = [
            _default_view(p) if view is None else MatrixView(*view)
            for p, view in zip(muon_params, muon_views)
        ]
        adamw_params = list(adamw_params)
        spectral_params = list(spectral_params)
        if adjust_lr_fn not in ADJUST_LR_FNS:
            raise ValueError(
                f"Muon adjust_lr_fn must be one of {list(ADJUST_LR_FNS)}, "
                f"got {adjust_lr_fn!r}."
            )
        if len(muon_params) == 0 and len(spectral_params) == 0:
            raise ValueError(
                "Muon has no parameters to orthogonalize: no nn.Linear/nn.Conv "
                "or DISCO layer weight, MuonWeightParameter or "
                "SpectralFilterParameter was selected for it."
            )
        for p in muon_params:
            if p.ndim < 2:
                raise ValueError(
                    f"Muon parameters must have ndim >= 2, got shape {tuple(p.shape)}."
                )
            if p.is_complex():
                raise ValueError(
                    "Muon does not support complex parameters; route them to "
                    "the AdamW group."
                )
        for p, view in zip(muon_params, views):
            _check_view(p, view)
        for p in spectral_params:
            if not isinstance(p, SpectralFilterParameter):
                raise ValueError(
                    "Spectral Muon parameters must be SpectralFilterParameter "
                    "instances, which record the per-mode matrix layout, got "
                    f"{type(p).__name__} of shape {tuple(p.shape)}."
                )
            if p.dtype not in (
                torch.float32,
                torch.float64,
                torch.complex64,
                torch.complex128,
            ):
                raise ValueError(
                    "Spectral Muon parameters must be float32/float64 (with "
                    "real/imaginary parts in the last dimension) or "
                    f"complex64/complex128, got {p.dtype}."
                )
        param_groups: list[dict[str, Any]] = [
            {
                "params": muon_params,
                "lr": lr,
                "momentum": momentum,
                "nesterov": nesterov,
                "weight_decay": weight_decay,
                "ns_steps": ns_steps,
                "adjust_lr_fn": adjust_lr_fn,
                # plain tuples, so the saved state needs no fme classes
                _MATRIX_VIEWS: [tuple(view) for view in views],
                _MUON_FLAG: True,
                _SPECTRAL_FLAG: False,
            }
        ]
        if len(spectral_params) > 0:
            param_groups.append(
                {
                    "params": spectral_params,
                    "lr": lr,
                    "momentum": momentum,
                    "nesterov": nesterov,
                    "weight_decay": weight_decay,
                    "ns_steps": ns_steps,
                    "adjust_lr_fn": adjust_lr_fn,
                    _MUON_FLAG: True,
                    _SPECTRAL_FLAG: True,
                }
            )
        if len(adamw_params) > 0:
            param_groups.append(
                {
                    "params": adamw_params,
                    "lr": adamw_lr,
                    "betas": tuple(adamw_betas),
                    "eps": adamw_eps,
                    "weight_decay": adamw_weight_decay,
                    _MUON_FLAG: False,
                    _SPECTRAL_FLAG: False,
                }
            )
        super().__init__(param_groups, dict())

    def __setstate__(self, state: dict[str, Any]) -> None:
        super().__setstate__(state)
        # Muon groups saved before adjust_lr_fn existed used "original".
        for group in self.param_groups:
            if group.get(_MUON_FLAG):
                group.setdefault("adjust_lr_fn", None)

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        # The matrix views follow the current model's layers, not the saved
        # state (which may predate them).
        views = [group.get(_MATRIX_VIEWS) for group in self.param_groups]
        super().load_state_dict(state_dict)
        for group, group_views in zip(self.param_groups, views):
            if group_views is not None:
                group[_MATRIX_VIEWS] = group_views

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            # Groups saved before the spectral group existed have no flag.
            if group.get(_SPECTRAL_FLAG, False):
                self._spectral_muon_step(group)
            elif group[_MUON_FLAG]:
                self._muon_step(group)
            else:
                self._adamw_step(group)
        return loss

    def _muon_step(self, group: dict[str, Any]) -> None:
        params: list[torch.Tensor] = []
        grads: list[torch.Tensor] = []
        bufs: list[torch.Tensor] = []
        # (original, matrices copy, view) to write back after the update
        write_back: list[tuple[torch.Tensor, torch.Tensor, MatrixView]] = []
        for p, view_tuple in zip(group["params"], group[_MATRIX_VIEWS], strict=True):
            view = MatrixView(*view_tuple)
            if p.grad is None:
                continue
            state = self.state[p]
            if len(state) == 0:
                state["momentum_buffer"] = torch.zeros_like(
                    p, memory_format=torch.contiguous_format
                )
            if not group["nesterov"] and p.dtype == torch.bfloat16:
                # _zeropower_via_newtonschulz casts its input with .bfloat16() and
                # then normalizes it in place; without Nesterov that input is
                # the momentum buffer itself, which would be overwritten.
                raise ValueError(
                    "Muon with nesterov=False does not support bfloat16 parameters."
                )
            # muon reads the gradient only, so a copy is fine.
            grads.extend(_as_matrices(p.grad, view)[0].unbind(0))
            for t, out in ((p, params), (state["momentum_buffer"], bufs)):
                matrices, is_copy = _as_matrices(t, view)
                out.extend(matrices.unbind(0))
                if is_copy:
                    write_back.append((t, matrices, view))
        if len(params) == 0:
            return
        muon(
            params,
            grads,
            bufs,
            lr=group["lr"],
            weight_decay=group["weight_decay"],
            momentum=group["momentum"],
            nesterov=group["nesterov"],
            ns_coefficients=(DEFAULT_A, DEFAULT_B, DEFAULT_C),
            ns_steps=group["ns_steps"],
            eps=EPS,
            adjust_lr_fn=group["adjust_lr_fn"],
        )
        for t, matrices, view in write_back:
            _write_back(t, matrices, view)

    def _spectral_muon_step(self, group: dict[str, Any]) -> None:
        params: list[SpectralFilterParameter] = []
        grads: list[torch.Tensor] = []
        bufs: list[torch.Tensor] = []
        for p in group["params"]:
            if p.grad is None:
                continue
            state = self.state[p]
            if len(state) == 0:
                state["momentum_buffer"] = torch.zeros_like(
                    p, memory_format=torch.contiguous_format
                )
            params.append(p)
            grads.append(p.grad)
            bufs.append(state["momentum_buffer"])
        if len(params) == 0:
            return
        spectral_muon(
            params,
            grads,
            bufs,
            lr=group["lr"],
            weight_decay=group["weight_decay"],
            momentum=group["momentum"],
            nesterov=group["nesterov"],
            ns_coefficients=(DEFAULT_A, DEFAULT_B, DEFAULT_C),
            ns_steps=group["ns_steps"],
            eps=EPS,
            adjust_lr_fn=group["adjust_lr_fn"],
        )

    def _adamw_step(self, group: dict[str, Any]) -> None:
        for p in group["params"]:
            if p.grad is None:
                continue
            state = self.state[p]
            if len(state) == 0:
                state["exp_avg"] = torch.zeros_like(p)
                state["exp_avg_sq"] = torch.zeros_like(p)
                state["step"] = 0
            state["step"] += 1
            update = adam_update(
                p.grad,
                state["exp_avg"],
                state["exp_avg_sq"],
                state["step"],
                group["betas"],
                group["eps"],
            )
            p.mul_(1 - group["lr"] * group["weight_decay"])
            p.add_(update, alpha=-group["lr"])


def is_muon_state_dict(state_dict: Mapping[str, Any]) -> bool:
    """Whether an optimizer state dict was saved by :class:`Muon`."""
    return any(_MUON_FLAG in g for g in state_dict.get("param_groups", []))


def check_muon_state_dict_compatible(
    optimizer: torch.optim.Optimizer, state_dict: Mapping[str, Any]
) -> None:
    """Raise if ``state_dict`` cannot be loaded into ``optimizer`` because one
    is a Muon optimizer and the other is not, or their Muon/AdamW group layout
    or group membership differs.

    ``torch.optim.Optimizer.load_state_dict`` only checks group and parameter
    counts, so without this check e.g. an AdamW state could be loaded into a
    single-group Muon optimizer and replace its hyperparameters.
    """
    current_is_muon = isinstance(optimizer, Muon)
    saved_is_muon = is_muon_state_dict(state_dict)
    if current_is_muon and not saved_is_muon:
        raise ValueError(
            "Cannot load an optimizer state saved by a non-Muon optimizer "
            "(e.g. Adam/AdamW) into a Muon optimizer. Start the optimizer "
            "state fresh instead of resuming it."
        )
    if saved_is_muon and not current_is_muon:
        raise ValueError(
            "Cannot load an optimizer state saved by a Muon optimizer into the "
            f"current {type(optimizer).__name__} optimizer. Start the optimizer state "
            "fresh instead of resuming it."
        )
    if current_is_muon:
        current_flags = [
            (g[_MUON_FLAG], g.get(_SPECTRAL_FLAG, False))
            for g in optimizer.param_groups
        ]
        saved_flags = [
            (g.get(_MUON_FLAG), g.get(_SPECTRAL_FLAG, False))
            for g in state_dict["param_groups"]
        ]
        if current_flags != saved_flags:
            hint = ""
            if any(spectral for _, spectral in current_flags) and not any(
                spectral for _, spectral in saved_flags
            ):
                hint = (
                    " The saved state predates the spectral Muon group, which "
                    "the current model's SpectralFilterParameter weights use."
                )
            raise ValueError(
                "Muon optimizer state has a different group layout "
                f"(flags {saved_flags}) than the current optimizer "
                f"({current_flags}).{hint} Start the optimizer state fresh "
                "instead of resuming it."
            )
        saved_sizes = [len(g["params"]) for g in state_dict["param_groups"]]
        current_sizes = [len(g["params"]) for g in optimizer.param_groups]
        if saved_sizes != current_sizes or _buffer_shapes_differ(optimizer, state_dict):
            raise ValueError(
                "Muon optimizer state assigns parameters to its groups "
                f"differently (group sizes {saved_sizes}) than the current "
                f"optimizer ({current_sizes}). Start the optimizer state fresh "
                "instead of resuming it."
            )


def _buffer_shapes_differ(
    optimizer: torch.optim.Optimizer, state_dict: Mapping[str, Any]
) -> bool:
    """Whether a saved per-parameter buffer's shape differs from the shape of
    the current parameter at the same group position.
    """
    saved_state = state_dict.get("state", {})
    for group, saved_group in zip(optimizer.param_groups, state_dict["param_groups"]):
        for param, saved_id in zip(group["params"], saved_group["params"]):
            state = saved_state.get(saved_id, {})
            for key in ("momentum_buffer", "exp_avg"):
                if key in state and state[key].shape != param.shape:
                    return True
    return False
