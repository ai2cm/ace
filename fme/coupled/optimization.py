import contextlib
import dataclasses
import logging
from collections.abc import Callable
from typing import Literal

import torch
from torch import nn

from fme.core.device import get_device
from fme.core.generics.optimization import OptimizationABC
from fme.core.optimization import (
    Checkpoint,
    NoCheckpoint,
    Optimization,
    OptimizationConfig,
)
from fme.core.typing_ import TensorDict, TensorMapping

_SHARED_FIELDS = (
    "enable_automatic_mixed_precision",
    "use_gradient_accumulation",
    "checkpoint",
)


@dataclasses.dataclass
class ComponentOptimizationConfig:
    """
    One optimizer and learning rate schedule per coupled component, over one
    shared backward pass.

    Each entry builds its optimizer over its component's parameters alone, so
    ``max_grad_norm`` clips that component's gradient norm, and
    ``resume_optimizer_ckpt_path`` and ``adamw_names`` take the same values as
    for training that component uncoupled. ``enable_automatic_mixed_precision``,
    ``use_gradient_accumulation`` and ``checkpoint`` act on the shared backward
    pass and must agree across entries. A ``ReduceLROnPlateau`` scheduler in
    either entry steps on the total validation loss of both components.

    Mixed precision autocasts to bfloat16 without a gradient scaler; a step
    whose gradients hold a non-finite value is skipped for both components.

    Parameters:
        type: Tag selecting this configuration as ``optimization``, in place of
            a single optimizer over both components.
        atmosphere: Optimization of the atmosphere's parameters.
        ocean: Optimization of the ocean's parameters.
    """

    type: Literal["per_component"]
    atmosphere: OptimizationConfig
    ocean: OptimizationConfig

    def __post_init__(self):
        for name in _SHARED_FIELDS:
            atmosphere_value = getattr(self.atmosphere, name)
            ocean_value = getattr(self.ocean, name)
            if atmosphere_value != ocean_value:
                raise ValueError(
                    f"optimization.atmosphere.{name} and "
                    f"optimization.ocean.{name} must agree, got "
                    f"{atmosphere_value!r} and {ocean_value!r}."
                )

    def build(
        self, modules: nn.ModuleList, n_atmosphere_modules: int, max_epochs: int
    ) -> "ComponentOptimization":
        """
        Args:
            modules: The coupled stepper's modules, atmosphere's first.
            n_atmosphere_modules: How many of ``modules`` are the atmosphere's.
            max_epochs: Total number of training epochs, for the schedulers.
        """
        return ComponentOptimization(
            atmosphere=_build_component(
                self.atmosphere, modules[:n_atmosphere_modules], max_epochs
            ),
            ocean=_build_component(
                self.ocean, modules[n_atmosphere_modules:], max_epochs
            ),
            enable_automatic_mixed_precision=(
                self.atmosphere.enable_automatic_mixed_precision
            ),
            use_gradient_accumulation=self.atmosphere.use_gradient_accumulation,
            get_checkpoint=self.atmosphere.checkpoint.build,
        )


def _build_component(
    config: OptimizationConfig, modules: nn.ModuleList, max_epochs: int
) -> Optimization:
    # ComponentOptimization owns the backward pass and autocast. Built with
    # gradient accumulation on, Optimization.step_weights does not run
    # backward itself; it only clips, steps and zeroes this component's
    # gradients.
    return dataclasses.replace(
        config, enable_automatic_mixed_precision=False, use_gradient_accumulation=True
    ).build(modules, max_epochs)


class ComponentOptimization(OptimizationABC):
    """
    One ``Optimization`` per coupled component over one shared backward pass.
    """

    def __init__(
        self,
        atmosphere: Optimization,
        ocean: Optimization,
        enable_automatic_mixed_precision: bool,
        use_gradient_accumulation: bool,
        get_checkpoint: Callable[[int], Checkpoint | NoCheckpoint],
    ):
        self._components = {"atmosphere": atmosphere, "ocean": ocean}
        self._enable_automatic_mixed_precision = enable_automatic_mixed_precision
        self._use_gradient_accumulation = use_gradient_accumulation
        self._get_checkpoint = get_checkpoint
        self._accumulated_loss = torch.tensor(0.0, device=get_device())

    @contextlib.contextmanager
    def autocast(self):
        enabled = self._enable_automatic_mixed_precision
        dtype = torch.bfloat16 if enabled else None
        with torch.amp.autocast("cuda", enabled=enabled, dtype=dtype):
            yield

    @property
    def learning_rate(self) -> float:
        raise NotImplementedError(
            "Per-component optimization has one learning rate per component."
        )

    def get_learning_rate_logs(self) -> dict[str, float]:
        logs: dict[str, float] = {}
        for name, optimization in self._components.items():
            for key, value in optimization.get_learning_rate_logs().items():
                logs[f"{key}/{name}"] = value
        return logs

    def set_learning_rate(self, lr: float):
        raise NotImplementedError(
            "Per-component optimization has one learning rate per component; "
            "setting a single learning rate (LR tuning) is not supported."
        )

    def set_mode(self, modules: nn.ModuleList):
        for m in modules:
            m.train()

    def step_scheduler(
        self, valid_loss: float | None = None, is_iteration: bool = False
    ):
        for optimization in self._components.values():
            optimization.step_scheduler(
                valid_loss=valid_loss, is_iteration=is_iteration
            )

    def detach_if_using_gradient_accumulation(self, state: TensorMapping) -> TensorDict:
        if self._use_gradient_accumulation:
            return {k: v.detach() for k, v in state.items()}
        return dict(state)

    def accumulate_loss(self, loss: torch.Tensor):
        with torch.no_grad():
            if torch.isnan(loss):
                raise ValueError("Loss is NaN-valued during training.")
        self._accumulated_loss += loss
        if self._use_gradient_accumulation:
            loss.backward()

    def checkpoint(self, module: nn.Module, step: int) -> nn.Module:
        return self._get_checkpoint(step)(module)

    def get_accumulated_loss(self) -> torch.Tensor:
        return self._accumulated_loss

    def _gradients_are_finite(self) -> bool:
        grads = [
            param.grad
            for optimization in self._components.values()
            for group in optimization.optimizer.param_groups
            for param in group["params"]
            if param.grad is not None
        ]
        if len(grads) == 0:
            return True
        return bool(torch.stack([g.isfinite().all() for g in grads]).all())

    def step_weights(self):
        if not self._use_gradient_accumulation:
            self._accumulated_loss.backward()
        if self._enable_automatic_mixed_precision and not self._gradients_are_finite():
            logging.warning("Skipping optimizer step: non-finite gradients.")
            for optimization in self._components.values():
                optimization.optimizer.zero_grad()
        else:
            for optimization in self._components.values():
                optimization.step_weights()
        self._accumulated_loss = torch.tensor(0.0, device=get_device())

    def get_state(self):
        return {
            name: optimization.get_state()
            for name, optimization in self._components.items()
        }

    def load_state(self, state):
        """
        Raises:
            ValueError: If ``state`` was not saved by a per-component
                optimization (e.g. it holds a single optimizer over both
                components).
        """
        if set(state) != set(self._components):
            raise ValueError(
                "Optimization state was not saved by per-component optimization "
                f"(its keys are {sorted(state)}), so it cannot resume "
                "per-component optimizers. To start per-component optimizers "
                "from uncoupled component checkpoints, start a new run with "
                "each component's resume_optimizer_ckpt_path."
            )
        for name, optimization in self._components.items():
            optimization.load_state(state[name])
