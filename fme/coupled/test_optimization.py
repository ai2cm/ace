import copy
import os

import pytest
import torch
from torch import nn

from fme.core.device import get_device
from fme.core.optimization import OptimizationConfig
from fme.core.scheduler import SchedulerConfig
from fme.coupled.optimization import ComponentOptimization, ComponentOptimizationConfig


def _modules(seed: int = 0) -> nn.ModuleList:
    """Two atmosphere modules followed by one ocean module."""
    torch.manual_seed(seed)
    return nn.ModuleList([nn.Linear(3, 2), nn.Linear(2, 2), nn.Linear(3, 1)]).to(
        get_device()
    )


def _loss(modules: nn.ModuleList, x: torch.Tensor) -> torch.Tensor:
    atmosphere = modules[1](modules[0](x))
    ocean = modules[2](x)
    return atmosphere.pow(2).mean() + ocean.pow(2).mean()


def _build(
    config: ComponentOptimizationConfig, modules: nn.ModuleList
) -> ComponentOptimization:
    return config.build(modules, n_atmosphere_modules=2, max_epochs=2)


def _train_steps(
    optimization, modules: nn.ModuleList, n_steps: int = 2, n_accumulate: int = 1
):
    torch.manual_seed(1)
    for _ in range(n_steps):
        for _ in range(n_accumulate):
            x = torch.randn(4, 3, device=get_device())
            with optimization.autocast():
                optimization.accumulate_loss(_loss(modules, x))
        optimization.step_weights()


def _params(modules: nn.ModuleList) -> list[torch.Tensor]:
    return [p.detach().clone() for p in modules.parameters()]


def test_shared_fields_must_agree():
    with pytest.raises(ValueError, match="use_gradient_accumulation must agree"):
        ComponentOptimizationConfig(
            type="per_component",
            atmosphere=OptimizationConfig(use_gradient_accumulation=True),
            ocean=OptimizationConfig(),
        )


@pytest.mark.parametrize("use_gradient_accumulation", [False, True])
def test_matches_one_uncoupled_optimization_per_component(
    use_gradient_accumulation: bool,
):
    atmosphere_config = OptimizationConfig(
        optimizer_type="AdamW",
        lr=0.01,
        max_grad_norm=0.1,
        use_gradient_accumulation=use_gradient_accumulation,
    )
    ocean_config = OptimizationConfig(
        optimizer_type="Adam",
        lr=0.1,
        use_gradient_accumulation=use_gradient_accumulation,
    )
    modules = _modules()
    optimization = _build(
        ComponentOptimizationConfig(
            type="per_component", atmosphere=atmosphere_config, ocean=ocean_config
        ),
        modules,
    )
    _train_steps(optimization, modules, n_accumulate=2)

    # Reference: each component trained by its own Optimization over the
    # same loss, as it would be uncoupled.
    reference_modules = _modules()
    references = [
        atmosphere_config.build(reference_modules[:2], max_epochs=2),
        ocean_config.build(reference_modules[2:], max_epochs=2),
    ]
    torch.manual_seed(1)
    for _ in range(2):
        losses = []
        for _ in range(2):
            x = torch.randn(4, 3, device=get_device())
            losses.append(_loss(reference_modules, x))
        sum(losses).backward()
        # clipping applies to the atmosphere's gradient norm alone
        torch.nn.utils.clip_grad_norm_(reference_modules[:2].parameters(), 0.1)
        for reference in references:
            reference.optimizer.step()
            reference.optimizer.zero_grad()

    for param, reference_param in zip(
        _params(modules), _params(reference_modules), strict=True
    ):
        torch.testing.assert_close(param, reference_param)
    assert not any(
        torch.equal(p, b) for p, b in zip(_params(modules), _params(_modules()))
    )


def test_learning_rate_logs_per_component():
    config = ComponentOptimizationConfig(
        type="per_component",
        atmosphere=OptimizationConfig(
            lr=0.01, scheduler=SchedulerConfig(type="StepLR", kwargs={"step_size": 1})
        ),
        ocean=OptimizationConfig(lr=0.5),
    )
    optimization = _build(config, _modules())
    assert optimization.get_learning_rate_logs() == {
        "lr/atmosphere": 0.01,
        "lr/ocean": 0.5,
    }
    optimization.step_scheduler()
    assert optimization.get_learning_rate_logs() == {
        "lr/atmosphere": pytest.approx(0.001),
        "lr/ocean": 0.5,
    }


def test_non_finite_gradient_skips_both_components_under_amp():
    config = ComponentOptimizationConfig(
        type="per_component",
        atmosphere=OptimizationConfig(enable_automatic_mixed_precision=True),
        ocean=OptimizationConfig(enable_automatic_mixed_precision=True),
    )
    modules = _modules()
    optimization = _build(config, modules)
    before = _params(modules)
    # finite loss and atmosphere gradients, infinite ocean weight gradient
    hook = modules[2].weight.register_hook(
        lambda grad: torch.full_like(grad, float("inf"))
    )
    _train_steps(optimization, modules, n_steps=1)
    hook.remove()
    for param, before_param in zip(_params(modules), before, strict=True):
        torch.testing.assert_close(param, before_param)
    assert all(p.grad is None for p in modules.parameters())
    # training continues with finite gradients
    _train_steps(optimization, modules, n_steps=1)
    assert all(
        not torch.equal(p, b) for p, b in zip(_params(modules), before, strict=True)
    )


def test_frozen_component_is_not_updated():
    modules = _modules()
    for param in modules[2].parameters():
        param.requires_grad_(False)
    optimization = _build(
        ComponentOptimizationConfig(
            type="per_component",
            atmosphere=OptimizationConfig(),
            ocean=OptimizationConfig(),
        ),
        modules,
    )
    ocean_before = [p.clone() for p in modules[2].parameters()]
    _train_steps(optimization, modules)
    for param, before in zip(modules[2].parameters(), ocean_before, strict=True):
        torch.testing.assert_close(param, before)


def test_state_round_trip():
    config = ComponentOptimizationConfig(
        type="per_component",
        atmosphere=OptimizationConfig(
            lr=0.01, scheduler=SchedulerConfig(type="StepLR", kwargs={"step_size": 1})
        ),
        ocean=OptimizationConfig(lr=0.1),
    )
    modules = _modules()
    optimization = _build(config, modules)
    _train_steps(optimization, modules)
    optimization.step_scheduler()
    state = copy.deepcopy(optimization.get_state())
    assert set(state) == {"atmosphere", "ocean"}

    restored_modules = copy.deepcopy(modules)
    restored = _build(config, restored_modules)
    restored.load_state(state)
    assert restored.get_learning_rate_logs() == optimization.get_learning_rate_logs()
    _train_steps(optimization, modules)
    _train_steps(restored, restored_modules)
    for param, restored_param in zip(
        _params(modules), _params(restored_modules), strict=True
    ):
        torch.testing.assert_close(param, restored_param)


def test_load_single_optimizer_state_raises():
    modules = _modules()
    single_state = OptimizationConfig().build(modules, max_epochs=2).get_state()
    optimization = _build(
        ComponentOptimizationConfig(
            type="per_component",
            atmosphere=OptimizationConfig(),
            ocean=OptimizationConfig(),
        ),
        modules,
    )
    with pytest.raises(ValueError, match="not saved by per-component optimization"):
        optimization.load_state(single_state)


def test_resume_component_from_uncoupled_checkpoint(tmp_path):
    uncoupled_modules = _modules()[2:]
    uncoupled = OptimizationConfig(lr=0.1).build(uncoupled_modules, max_epochs=2)
    torch.manual_seed(1)
    for _ in range(2):
        x = torch.randn(4, 3, device=get_device())
        uncoupled.accumulate_loss(uncoupled_modules[0](x).pow(2).mean())
        uncoupled.step_weights()
    path = os.path.join(tmp_path, "ckpt.tar")
    torch.save({"optimization": uncoupled.get_state()}, path)

    optimization = _build(
        ComponentOptimizationConfig(
            type="per_component",
            atmosphere=OptimizationConfig(),
            ocean=OptimizationConfig(lr=0.01, resume_optimizer_ckpt_path=path),
        ),
        _modules(),
    )
    ocean_state = optimization.get_state()["ocean"]["optimizer_state_dict"]["state"]
    uncoupled_state = uncoupled.optimizer.state_dict()["state"]
    assert ocean_state.keys() == uncoupled_state.keys()
    for param_id, param_state in uncoupled_state.items():
        torch.testing.assert_close(
            ocean_state[param_id]["exp_avg"], param_state["exp_avg"]
        )
    assert optimization.get_learning_rate_logs()["lr/ocean"] == 0.01
    atmosphere_state = optimization.get_state()["atmosphere"]["optimizer_state_dict"]
    assert atmosphere_state["state"] == {}
