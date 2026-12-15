import copy
import logging
import math
import pickle
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn as nn

import fme
from fme.core import muon as fme_muon
from fme.core import sht
from fme.core.disco import DiscreteContinuousConvS2
from fme.core.muon import (
    MatrixView,
    Muon,
    check_muon_state_dict_compatible,
    folded_groups_view,
)
from fme.core.muon_weight_parameter import MuonWeightParameter
from fme.core.optimization import Optimization, OptimizationConfig
from fme.core.scheduler import SchedulerConfig
from fme.core.spectral_filter_parameter import SpectralFilterParameter


class _ConvNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(2, 4, kernel_size=3, padding=1)
        self.norm = nn.LayerNorm(5)
        # zero-initialized 1x1 projection, like MultiResolutionFiLM.W_scale
        self.W_scale = nn.Conv2d(4, 4, kernel_size=1, bias=False)
        nn.init.zeros_(self.W_scale.weight)

    def forward(self, x):
        h = self.norm(self.conv(x))
        return h * (1.0 + self.W_scale(h))


def _muon_config(**overrides) -> OptimizationConfig:
    kwargs: dict[str, Any] = {
        "optimizer_type": "Muon",
        "lr": 0.02,
        "kwargs": {"adamw_lr": 1e-3},
        "scheduler": SchedulerConfig(),
    }
    kwargs.update(overrides)
    return OptimizationConfig(**kwargs)


def _build(model: nn.Module, config: OptimizationConfig) -> Optimization:
    return config.build(nn.ModuleList([model]), max_epochs=10)


def _group_ids(optimization: Optimization) -> tuple[set[int], set[int]]:
    """Return the ids of the Muon and AdamW group parameters."""
    muon: set[int] = set()
    adamw: set[int] = set()
    for group in optimization.optimizer.param_groups:
        ids = {id(p) for p in group["params"]}
        (muon if group["use_muon"] else adamw).update(ids)
    return muon, adamw


def _train_steps(model: nn.Module, optimization: Optimization, x, n: int) -> list:
    losses = []
    for _ in range(n):
        loss = model(x).pow(2).mean()
        losses.append(loss.item())
        optimization.accumulate_loss(loss)
        optimization.step_weights()
    return losses


def _data() -> torch.Tensor:
    return torch.randn(8, 2, 5, 5, device=fme.get_device())


def test_muon_grouping():
    model = _ConvNet().to(fme.get_device())
    optimization = _build(model, _muon_config())
    muon, adamw = _group_ids(optimization)
    assert muon == {id(model.conv.weight), id(model.W_scale.weight)}
    assert adamw == {
        id(model.conv.bias),
        id(model.norm.weight),
        id(model.norm.bias),
    }
    assert optimization.learning_rate == 0.02
    assert optimization.optimizer.param_groups[1]["lr"] == 1e-3


def test_muon_adamw_names_routes_matrix_to_adamw():
    model = _ConvNet().to(fme.get_device())
    optimization = _build(model, _muon_config(adamw_names=["W_scale"]))
    muon, adamw = _group_ids(optimization)
    assert muon == {id(model.conv.weight)}
    assert id(model.W_scale.weight) in adamw


def test_muon_adamw_names_unmatched_raises():
    model = _ConvNet().to(fme.get_device())
    with pytest.raises(ValueError, match="matched no parameter"):
        _build(model, _muon_config(adamw_names=["W_scale", "not_a_param"]))


class _MixedNet(nn.Module):
    """Layer weights, raw matrices and a MuonWeightParameter."""

    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(4, 6)
        self.conv1d = nn.Conv1d(2, 3, kernel_size=3)
        self.conv3d = nn.Conv3d(2, 3, kernel_size=1, bias=False)
        self.grouped_conv = nn.Conv2d(4, 6, kernel_size=3, groups=2, bias=False)
        self.conv_transpose = nn.ConvTranspose2d(4, 6, kernel_size=2, bias=False)
        self.disco = DiscreteContinuousConvS2(
            4, 6, in_shape=(8, 16), out_shape=(8, 16), kernel_shape=(3, 3), groups=2
        )
        self.custom = MuonWeightParameter(torch.randn(5, 2, 4), dims=((0,), (2,)))
        self.raw = nn.Parameter(torch.randn(3, 4))
        self.norm = nn.LayerNorm([2, 3])


def _group_names(model: nn.Module, optimization: Optimization) -> set[str]:
    """Names of the parameters in the Muon groups."""
    muon, _ = _group_ids(optimization)
    return {name for name, p in model.named_parameters() if id(p) in muon}


def _views(model: nn.Module, optimization: Optimization) -> dict[str, MatrixView]:
    """The matrix view of each Muon-group parameter, by name."""
    optimizer = optimization.optimizer
    assert isinstance(optimizer, Muon)
    params = optimizer.param_groups[0]["params"]
    views = {id(p): v for p, v in zip(params, optimizer._matrix_views, strict=True)}
    return {
        name: views[id(p)] for name, p in model.named_parameters() if id(p) in views
    }


def test_muon_selects_layer_weights_and_muon_weight_parameters():
    model = _MixedNet().to(fme.get_device())
    optimization = _build(model, _muon_config())
    views = _views(model, optimization)
    assert set(views) == {
        "linear.weight",
        "conv1d.weight",
        "conv3d.weight",
        "grouped_conv.weight",
        "conv_transpose.weight",
        "disco.weight",
        "custom",
    }
    assert views["linear.weight"] == MatrixView((6, 4), (0,), (1,))
    assert views["grouped_conv.weight"] == MatrixView((2, 3, 2, 3, 3), (1,), (2, 3, 4))
    # nn.ConvTranspose2d weight is (in, out // groups, k, k)
    assert views["conv_transpose.weight"] == MatrixView((4, 6, 2, 2), (0,), (1, 2, 3))
    assert views["disco.weight"].shape[0] == 2
    assert views["custom"] == MatrixView((5, 2, 4), (0,), (2,))


def test_adamw_names_overrides_layer_weight_selection():
    model = _MixedNet().to(fme.get_device())
    optimization = _build(model, _muon_config(adamw_names=["conv", "disco", "custom"]))
    assert _group_names(model, optimization) == {"linear.weight"}


def test_muon_logs_parameter_split(caplog):
    model = _MixedNet().to(fme.get_device())
    with caplog.at_level(logging.INFO):
        _build(model, _muon_config())
    assert "7 Muon, 0 spectral Muon, 6 AdamW parameters" in caplog.text
    assert "['0.raw', '0.norm.weight', '0.norm.bias']" in caplog.text


def test_distributed_disco_routes_to_muon_by_module_type():
    """The distributed DISCO convolution (torch-harmonics, plain nn.Parameter
    weight) is selected by module type, grouped like fme's DISCO."""
    conv = sht.DistributedDiscreteContinuousConvS2(
        4, 6, in_shape=(8, 16), out_shape=(8, 16), kernel_shape=(3, 3), groups=2
    ).to(fme.get_device())
    optimization = _build(conv, _muon_config())
    assert _views(conv, optimization) == {
        "weight": MatrixView((2, 3, 2, conv.weight.shape[2]), (1,), (2, 3))
    }


def test_muon_weight_parameter_dims_override_layer_view():
    """A layer weight that is a MuonWeightParameter uses its declared dims,
    not the folded-groups view inferred from the layer."""
    conv = nn.Conv2d(4, 6, kernel_size=3, groups=2, bias=False)
    conv.weight = MuonWeightParameter(conv.weight.detach(), dims=((0,), (1, 2, 3)))
    optimization = _build(conv.to(fme.get_device()), _muon_config())
    assert _views(conv, optimization) == {
        "weight": MatrixView((6, 2, 3, 3), (0,), (1, 2, 3))
    }


def _vector_layers() -> dict[str, nn.Module]:
    custom = nn.Module()
    custom.weight = MuonWeightParameter(torch.randn(5, 2, 1), dims=((0,), (2,)))
    return {
        "depthwise_1x1": nn.Conv2d(4, 4, kernel_size=1, groups=4),
        "depthwise_3x3": nn.Conv2d(4, 4, kernel_size=3, groups=4),
        "linear_in_1": nn.Linear(1, 5),
        "linear_out_1": nn.Linear(5, 1),
        "muon_weight_parameter": custom,
    }


@pytest.mark.parametrize("name", list(_vector_layers()))
def test_vector_matrices_go_to_adamw(name: str, caplog):
    """A weight whose Muon matrices are vectors (at least one of rows or cols
    has length 1) goes to AdamW, since orthogonalizing a vector only
    normalizes it."""
    layer = _vector_layers()[name].to(fme.get_device())
    model = nn.ModuleDict({"layer": layer, "linear": nn.Linear(4, 6)})
    with caplog.at_level(logging.INFO):
        optimization = _build(model, _muon_config())
    assert _group_names(model, optimization) == {"linear.weight"}
    assert (
        "matrices would be vectors (rows or cols of length 1): ['0.layer.weight']"
        in (caplog.text)
    )


def test_grouped_conv_with_matrix_blocks_stays_on_muon():
    conv = nn.Conv2d(4, 6, kernel_size=1, groups=2, bias=False)
    optimization = _build(conv.to(fme.get_device()), _muon_config())
    assert _views(conv, optimization) == {
        "weight": MatrixView((2, 3, 2, 1, 1), (1,), (2, 3, 4))
    }


def test_muon_warns_when_only_raw_matrices():
    """A model whose matrices are all raw parameters gets no Muon updates
    except its spectral weights, which is unexpected."""
    model = nn.Module()
    model.raw = nn.Parameter(torch.randn(3, 4))
    model.spectral = SpectralFilterParameter(
        torch.randn(3, 3, 2, 2), in_dim=0, out_dim=1
    )
    with pytest.warns(UserWarning, match="MuonWeightParameter"):
        _build(model.to(fme.get_device()), _muon_config())


def test_muon_state_with_swapped_members_raises():
    """Equal group sizes are not enough: a buffer whose shape differs from the
    parameter at its position means the membership changed."""
    a = nn.Parameter(torch.randn(3, 4))
    b = nn.Parameter(torch.randn(5, 4))
    saved = Muon([a], [b], lr=0.02)
    a.grad, b.grad = torch.randn_like(a), torch.randn_like(b)
    saved.step()
    with pytest.raises(ValueError, match="assigns parameters to its groups"):
        check_muon_state_dict_compatible(Muon([b], [a], lr=0.02), saved.state_dict())


def test_muon_state_with_different_group_sizes_raises():
    a = nn.Parameter(torch.randn(3, 4))
    b = nn.Parameter(torch.randn(3, 4))
    c = nn.Parameter(torch.randn(3))
    saved = Muon([a], [b, c], lr=0.02)
    with pytest.raises(ValueError, match="assigns parameters to its groups"):
        check_muon_state_dict_compatible(Muon([a, b], [c], lr=0.02), saved.state_dict())


def _muon_steps(params: list[nn.Parameter], grads: list[list[torch.Tensor]], **kwargs):
    optimizer = Muon(params, [], **kwargs)
    for step_grads in grads:
        for p, grad in zip(params, step_grads):
            p.grad = grad.clone()
        optimizer.step()
    return optimizer


_STEP_KWARGS: dict[str, Any] = dict(
    lr=0.02, weight_decay=0.1, adjust_lr_fn="match_rms_adamw"
)


@pytest.mark.parametrize("nesterov", [True, False])
def test_muon_weight_parameter_with_inner_group_dim(nesterov: bool):
    """A weight (out, groups, in) with dims=((0,), (2,)) gets the Muon update
    of each W[:, g, :] separately, with the slice's shape setting the
    step-size adjustment."""
    torch.manual_seed(0)
    out, groups, in_ = 6, 3, 4
    weight = torch.randn(out, groups, in_, device=fme.get_device())
    param = MuonWeightParameter(weight.clone(), dims=((0,), (2,)))
    slices = [nn.Parameter(weight[:, g, :].clone()) for g in range(groups)]
    grads = [torch.randn_like(weight) for _ in range(3)]
    kwargs = dict(_STEP_KWARGS, nesterov=nesterov)
    optimizer = _muon_steps([param], [[g] for g in grads], **kwargs)
    _muon_steps(slices, [[g[:, i, :] for i in range(groups)] for g in grads], **kwargs)
    torch.testing.assert_close(param.detach(), torch.stack(slices, dim=1).detach())
    assert optimizer.state[param]["momentum_buffer"].shape == weight.shape


def test_muon_weight_parameter_with_multi_dim_cols():
    """dims=((1,), (3, 0)) on (a, out, groups, b) is one (out, b * a) matrix
    per group, with the columns in the order the dims name them."""
    torch.manual_seed(0)
    a, out, groups, b = 3, 5, 2, 4
    weight = torch.randn(a, out, groups, b, device=fme.get_device())
    param = MuonWeightParameter(weight.clone(), dims=((1,), (3, 0)))

    def matrices(t: torch.Tensor) -> list[torch.Tensor]:
        return [
            t[:, :, g, :].permute(1, 2, 0).reshape(out, b * a) for g in range(groups)
        ]

    reference = [nn.Parameter(m.clone()) for m in matrices(weight)]
    grads = [torch.randn_like(weight) for _ in range(3)]
    _muon_steps([param], [[g] for g in grads], **_STEP_KWARGS)
    _muon_steps(reference, [matrices(g) for g in grads], **_STEP_KWARGS)
    expected = torch.stack(
        [m.detach().reshape(out, b, a).permute(2, 0, 1) for m in reference], dim=2
    )
    torch.testing.assert_close(param.detach(), expected)


def test_muon_weight_parameter_non_contiguous_with_size_one_batch_dim():
    """A non-contiguous weight whose permuted view needs no copy is updated
    through the view, like the same weight stored contiguously."""
    torch.manual_seed(0)
    weight = torch.randn(6, 1, 4, device=fme.get_device())
    non_contiguous = weight.transpose(0, 2).contiguous().transpose(0, 2)
    assert not non_contiguous.is_contiguous()
    params = [
        MuonWeightParameter(
            w.clone(memory_format=torch.preserve_format), dims=((0,), (2,))
        )
        for w in (weight, non_contiguous)
    ]
    grads = [[torch.randn_like(weight)] for _ in range(3)]
    for param in params:
        _muon_steps([param], grads, **_STEP_KWARGS)
    assert not params[1].is_contiguous()
    torch.testing.assert_close(params[1].detach(), params[0].detach())


def test_muon_weight_parameter_with_leading_dims_matches_plain_weight():
    """dims=((0,), (1, 2)) is the plain (out, -1) flattening."""
    torch.manual_seed(0)
    weight = torch.randn(6, 4, 3, device=fme.get_device())
    plain = nn.Parameter(weight.clone())
    param = MuonWeightParameter(weight.clone(), dims=((0,), (1, 2)))
    grads = [[torch.randn_like(weight)] for _ in range(3)]
    _muon_steps([plain], grads, **_STEP_KWARGS)
    _muon_steps([param], grads, **_STEP_KWARGS)
    torch.testing.assert_close(param.detach(), plain.detach(), rtol=0, atol=0)


def _conv_layers():
    return {
        "conv": nn.Conv2d(4, 6, kernel_size=3, groups=2, bias=False),
        "conv_ungrouped": nn.Conv2d(4, 6, kernel_size=3, bias=False),
        "conv_transpose": nn.ConvTranspose2d(4, 6, kernel_size=3, groups=2, bias=False),
        "disco": DiscreteContinuousConvS2(
            4, 6, in_shape=(8, 16), out_shape=(8, 16), kernel_shape=(3, 3), groups=2
        ),
    }


@pytest.mark.parametrize("name", list(_conv_layers()))
def test_grouped_layer_orthogonalizes_each_group(name: str):
    """A grouped layer's weight gets the Muon update of each block of
    shape[0] // groups rows (output channels for Conv and DISCO, input
    channels for ConvTranspose); groups=1 is the plain (shape[0], -1) update."""
    torch.manual_seed(0)
    layer = _conv_layers()[name].to(fme.get_device())
    groups = layer.groups
    weight = layer.weight.detach().clone()
    blocks = [nn.Parameter(block.clone()) for block in weight.chunk(groups)]
    optimization = _build(layer, _muon_config(kwargs={"adamw_lr": 1e-3}))
    blocks_optimizer = Muon(blocks, [], lr=0.02)
    for _ in range(3):
        grad = torch.randn_like(weight)
        layer.weight.grad = grad.clone()
        for block, block_grad in zip(blocks, grad.chunk(groups)):
            block.grad = block_grad.clone()
        optimization.optimizer.step()
        blocks_optimizer.step()
    torch.testing.assert_close(layer.weight.detach(), torch.cat(blocks).detach())


def test_muon_state_round_trip_without_matrix_views():
    """Matrix views are not saved; reloading the state into an optimizer
    built from the same model continues the same trajectory."""
    torch.manual_seed(0)
    weight = torch.randn(6, 2, 4, device=fme.get_device())
    grads = [torch.randn_like(weight) for _ in range(4)]
    params = [MuonWeightParameter(weight.clone(), dims=((0,), (2,))) for _ in range(2)]
    optimizer = _muon_steps(params[:1], [[g] for g in grads[:2]], **_STEP_KWARGS)
    state = copy.deepcopy(optimizer.state_dict())
    assert not any("view" in key for g in state["param_groups"] for key in g)
    for grad in grads[2:]:
        params[0].grad = grad.clone()
        optimizer.step()
    # the second copy reaches the saved weights, then resumes the saved state
    _muon_steps(params[1:], [[g] for g in grads[:2]], **_STEP_KWARGS)
    resumed = Muon(params[1:], [], **_STEP_KWARGS)
    resumed.load_state_dict(state)
    for grad in grads[2:]:
        params[1].grad = grad.clone()
        resumed.step()
    torch.testing.assert_close(params[1].detach(), params[0].detach())


def test_muon_rejects_invalid_matrix_views():
    param = nn.Parameter(torch.randn(6, 2))
    with pytest.raises(ValueError, match="divide"):
        Muon([param], [], lr=0.02, muon_views=[folded_groups_view((6, 2), 4)])
    for view in (
        MatrixView((6, 3), (0,), (1,)),
        MatrixView((6, 2), (0,), ()),
        MatrixView((6, 2), (0,), (0,)),
        MatrixView((6, 2), (0,), (2,)),
    ):
        with pytest.raises(ValueError, match="Invalid Muon matrix view"):
            Muon([param], [], lr=0.02, muon_views=[view])


@pytest.mark.parametrize(
    "dims, match",
    [
        (((0,), ()), "non-empty"),
        (((), (1,)), "non-empty"),
        (((0,), (0, 1)), "distinct"),
        (((0,), (3,)), "out of range"),
    ],
)
def test_muon_weight_parameter_validates_dims(dims, match: str):
    with pytest.raises(ValueError, match=match):
        MuonWeightParameter(torch.randn(4, 2, 3), dims=dims)
    with pytest.raises(ValueError, match="at least 2 dimensions"):
        MuonWeightParameter(torch.randn(4), dims=((0,), (0,)))


def test_muon_weight_parameter_keeps_dims():
    """dims survive deepcopy, pickling, load_state_dict and Module.to."""
    module = nn.Module()
    module.weight = MuonWeightParameter(torch.randn(4, 2, 3), dims=((0,), (-1,)))
    assert module.weight.col_dims == (2,)
    copies = [
        copy.deepcopy(module).weight,
        pickle.loads(pickle.dumps(module)).weight,
        copy.deepcopy(module).to(torch.float64).weight,
        copy.deepcopy(module).half().weight,
    ]
    loaded = nn.Module()
    loaded.weight = MuonWeightParameter(torch.zeros(4, 2, 3), dims=((0,), (2,)))
    loaded.load_state_dict(module.state_dict())
    for param in copies + [loaded.weight]:
        assert isinstance(param, MuonWeightParameter)
        assert (param.row_dims, param.col_dims) == ((0,), (2,))
    torch.testing.assert_close(loaded.weight.detach(), module.weight.detach())


def test_muon_requires_matrix_parameter():
    model = nn.LayerNorm(4).to(fme.get_device())
    with pytest.raises(ValueError, match="no parameters to orthogonalize"):
        _build(model, _muon_config())


def test_muon_config_validation():
    with pytest.raises(ValueError, match="adamw_lr"):
        _muon_config(kwargs={})
    with pytest.raises(ValueError, match="Unknown kwargs"):
        _muon_config(kwargs={"adamw_lr": 1e-3, "betas": (0.9, 0.95)})
    with pytest.raises(ValueError, match="adjust_lr_fn"):
        _muon_config(kwargs={"adamw_lr": 1e-3, "adjust_lr_fn": "spectral"})
    with pytest.raises(ValueError, match="only used with optimizer_type='Muon'"):
        OptimizationConfig(optimizer_type="AdamW", adamw_names=["W_scale"])


def test_muon_hyperparameters_from_kwargs():
    model = _ConvNet().to(fme.get_device())
    config = _muon_config(
        kwargs={
            "momentum": 0.9,
            "nesterov": False,
            "weight_decay": 0.1,
            "ns_steps": 3,
            "adjust_lr_fn": "match_rms_adamw",
            "adamw_lr": 3e-4,
            "adamw_betas": [0.8, 0.95],
            "adamw_eps": 1e-10,
            "adamw_weight_decay": 0.01,
        }
    )
    muon_group, adamw_group = _build(model, config).optimizer.param_groups
    assert muon_group["momentum"] == 0.9
    assert muon_group["nesterov"] is False
    assert muon_group["weight_decay"] == 0.1
    assert muon_group["ns_steps"] == 3
    assert muon_group["adjust_lr_fn"] == "match_rms_adamw"
    assert adamw_group["lr"] == 3e-4
    assert adamw_group["betas"] == (0.8, 0.95)
    assert adamw_group["eps"] == 1e-10
    assert adamw_group["weight_decay"] == 0.01


@pytest.mark.parametrize("enable_amp", [False, True])
@pytest.mark.parametrize("max_grad_norm", [None, 0.1])
def test_muon_step_reduces_loss(enable_amp: bool, max_grad_norm: float | None):
    torch.manual_seed(0)
    model = _ConvNet().to(fme.get_device())
    optimization = _build(
        model,
        _muon_config(
            enable_automatic_mixed_precision=enable_amp, max_grad_norm=max_grad_norm
        ),
    )
    x = _data()
    losses = _train_steps(model, optimization, x, n=2)
    assert losses[1] < losses[0]
    if max_grad_norm is not None:
        assert optimization._last_grad_norm is not None


def test_muon_first_step_moves_zero_init_matrix_unless_excluded():
    """Muon gives a zero-initialized matrix a unit-scale step on step 1;
    routing it to AdamW keeps the step at the AdamW lr scale."""
    for adamw_names, max_expected in [([], None), (["W_scale"], 2e-3)]:
        torch.manual_seed(0)
        model = _ConvNet().to(fme.get_device())
        optimization = _build(model, _muon_config(adamw_names=adamw_names))
        _train_steps(model, optimization, _data(), n=1)
        moved = model.W_scale.weight.abs().max().item()
        if max_expected is None:
            assert moved > 2e-3
        else:
            assert moved <= max_expected


def test_muon_state_round_trip():
    """Saving and reloading Muon state gives the same trajectory as
    uninterrupted training, including the LR schedule of both groups."""
    torch.manual_seed(0)
    scheduler = SchedulerConfig(type="CosineAnnealingLR", kwargs={"T_max": 6})
    config = _muon_config(scheduler=scheduler)
    model = _ConvNet().to(fme.get_device())
    optimization = _build(model, config)
    x = _data()
    for _ in range(3):
        _train_steps(model, optimization, x, n=1)
        optimization.step_scheduler()
    saved_state = copy.deepcopy(optimization.get_state())
    saved_model = copy.deepcopy(model.state_dict())
    for _ in range(3):
        _train_steps(model, optimization, x, n=1)
        optimization.step_scheduler()

    model2 = _ConvNet().to(fme.get_device())
    model2.load_state_dict(saved_model)
    optimization2 = _build(model2, config)
    optimization2.load_state(saved_state)
    assert [g["lr"] for g in optimization2.optimizer.param_groups] == [
        g["lr"] for g in saved_state["optimizer_state_dict"]["param_groups"]
    ]
    for _ in range(3):
        _train_steps(model2, optimization2, x, n=1)
        optimization2.step_scheduler()

    for (name, p1), p2 in zip(model.state_dict().items(), model2.state_dict().values()):
        torch.testing.assert_close(p1, p2, msg=name)
    assert [g["lr"] for g in optimization.optimizer.param_groups] == [
        g["lr"] for g in optimization2.optimizer.param_groups
    ]


def _trained_state(config: OptimizationConfig) -> dict:
    torch.manual_seed(0)
    model = _ConvNet().to(fme.get_device())
    optimization = _build(model, config)
    _train_steps(model, optimization, _data(), n=1)
    return optimization.get_state()


@pytest.mark.parametrize("finetune", [False, True])
def test_load_adamw_state_into_muon_raises(finetune: bool):
    adamw_state = _trained_state(OptimizationConfig(optimizer_type="AdamW"))
    optimization = _build(_ConvNet().to(fme.get_device()), _muon_config())
    with pytest.raises(ValueError, match="non-Muon optimizer"):
        if finetune:
            optimization.load_optimizer_state_for_finetuning(adamw_state)
        else:
            optimization.load_state(adamw_state)


@pytest.mark.parametrize("finetune", [False, True])
def test_load_muon_state_into_adamw_raises(finetune: bool):
    muon_state = _trained_state(_muon_config())
    optimization = _build(
        _ConvNet().to(fme.get_device()), OptimizationConfig(optimizer_type="AdamW")
    )
    with pytest.raises(ValueError, match="saved by a Muon optimizer"):
        if finetune:
            optimization.load_optimizer_state_for_finetuning(muon_state)
        else:
            optimization.load_state(muon_state)


def test_load_adamw_state_into_single_group_muon_raises():
    """With no AdamW parameters Muon has one group, so torch's group-count
    check alone would not catch an AdamW state."""
    model = nn.Linear(3, 3, bias=False).to(fme.get_device())
    adamw = torch.optim.AdamW(model.parameters())
    model(torch.randn(2, 3, device=fme.get_device())).sum().backward()
    adamw.step()
    optimization = _build(model, _muon_config())
    assert len(optimization.optimizer.param_groups) == 1
    with pytest.raises(ValueError, match="non-Muon optimizer"):
        optimization.load_state(
            {
                "optimizer_state_dict": adamw.state_dict(),
                "scheduler_state_dict": optimization.scheduler.state_dict(),
                "gscaler_state_dict": None,
            }
        )


def test_muon_set_learning_rate_preserves_group_ratio():
    model = _ConvNet().to(fme.get_device())
    optimization = _build(model, _muon_config())
    optimization.set_learning_rate(0.04)
    lrs = [g["lr"] for g in optimization.optimizer.param_groups]
    assert lrs == pytest.approx([0.04, 2e-3])
    assert optimization.learning_rate == 0.04


def test_muon_invalid_adjust_lr_fn_raises():
    with pytest.raises(ValueError, match="adjust_lr_fn"):
        Muon([nn.Parameter(torch.randn(3, 3))], [], lr=0.02, adjust_lr_fn="spectral")


@pytest.mark.parametrize("nesterov", [True, False])
@pytest.mark.parametrize("adjust_lr_fn", [None, "match_rms_adamw"])
def test_copied_muon_matches_torch(nesterov: bool, adjust_lr_fn: str | None):
    """fme.core.muon.muon is a copy of torch's functional Muon; where torch
    ships it (torch >= 2.9), the two give identical updates."""
    torch_muon = pytest.importorskip("torch.optim._muon")
    assert (
        torch_muon.DEFAULT_A,
        torch_muon.DEFAULT_B,
        torch_muon.DEFAULT_C,
        torch_muon.DEFAULT_NS_STEPS,
        torch_muon.EPS,
    ) == (
        fme_muon.DEFAULT_A,
        fme_muon.DEFAULT_B,
        fme_muon.DEFAULT_C,
        fme_muon.DEFAULT_NS_STEPS,
        fme_muon.EPS,
    )
    torch.manual_seed(0)
    device = fme.get_device()
    shapes = [(4, 27), (24, 6), (6, 24)]
    params = [torch.randn(shape, device=device) for shape in shapes]
    bufs = [torch.randn_like(p) for p in params]
    copies = {
        name: ([p.clone() for p in params], [b.clone() for b in bufs])
        for name in ("fme", "torch")
    }
    kwargs: dict[str, Any] = dict(
        lr=0.02,
        weight_decay=0.1,
        momentum=0.9,
        nesterov=nesterov,
        ns_coefficients=(
            fme_muon.DEFAULT_A,
            fme_muon.DEFAULT_B,
            fme_muon.DEFAULT_C,
        ),
        ns_steps=fme_muon.DEFAULT_NS_STEPS,
        eps=fme_muon.EPS,
        adjust_lr_fn=adjust_lr_fn,
    )
    for _ in range(3):
        grads = [torch.randn_like(p) for p in params]
        fme_params, fme_bufs = copies["fme"]
        fme_muon.muon(fme_params, grads, fme_bufs, **kwargs)
        torch_params, torch_bufs = copies["torch"]
        torch_muon.muon(torch_params, grads, torch_bufs, **kwargs, has_complex=False)
    for fme_t, torch_t in zip(
        copies["fme"][0] + copies["fme"][1], copies["torch"][0] + copies["torch"][1]
    ):
        torch.testing.assert_close(fme_t, torch_t, rtol=0, atol=0)


def _newtonschulz5(G: torch.Tensor) -> torch.Tensor:
    return fme_muon._zeropower_via_newtonschulz(
        G,
        (fme_muon.DEFAULT_A, fme_muon.DEFAULT_B, fme_muon.DEFAULT_C),
        fme_muon.DEFAULT_NS_STEPS,
        fme_muon.EPS,
    )


def _reference_muon_step(
    p: torch.Tensor,
    grad: torch.Tensor,
    momentum_buffer: torch.Tensor,
    lr: float,
    momentum: float,
    nesterov: bool,
    weight_decay: float,
) -> None:
    """One Muon step (default adjust_lr_fn) on a parameter of any shape, in
    place."""
    momentum_buffer.lerp_(grad, 1 - momentum)
    update = grad.lerp(momentum_buffer, momentum) if nesterov else momentum_buffer
    update = _newtonschulz5(update.reshape(update.shape[0], -1))
    update = update * max(1, update.size(-2) / update.size(-1)) ** 0.5
    p.mul_(1 - lr * weight_decay)
    p.add_(update.reshape(p.shape).to(p.dtype), alpha=-lr)


@pytest.mark.parametrize("nesterov", [True, False])
def test_muon_matches_reference_step(nesterov: bool):
    """The optimizer applies the Muon update to a 4D conv kernel through its
    (C_out, -1) matrix, and to tall and wide matrices, keeping momentum
    buffers in the parameter's shape."""
    torch.manual_seed(0)
    device = fme.get_device()
    lr, momentum, weight_decay, n_steps = 0.02, 0.9, 0.1, 4
    # conv kernel (4, 3, 3, 3) flattens to wide (4, 27); (24, 6) is tall
    shapes = [(4, 3, 3, 3), (24, 6), (6, 24)]
    params = [nn.Parameter(torch.randn(shape, device=device)) for shape in shapes]
    ref_params = [p.detach().clone() for p in params]
    ref_bufs = [torch.zeros_like(p) for p in params]
    optimizer = Muon(
        params,
        [],
        lr=lr,
        momentum=momentum,
        nesterov=nesterov,
        weight_decay=weight_decay,
    )
    for _ in range(n_steps):
        grads = [torch.randn_like(p) for p in params]
        for p, g in zip(params, grads):
            p.grad = g.clone()
        optimizer.step()
        for p, g, buf in zip(ref_params, grads, ref_bufs):
            _reference_muon_step(p, g, buf, lr, momentum, nesterov, weight_decay)
    for p, ref, ref_buf in zip(params, ref_params, ref_bufs):
        buf = optimizer.state[p]["momentum_buffer"]
        assert buf.shape == p.shape
        torch.testing.assert_close(buf, ref_buf)
        torch.testing.assert_close(p.detach(), ref)


def test_muon_non_contiguous_param_and_grad():
    """Updates write through to non-contiguous (channels_last) parameters."""
    torch.manual_seed(0)
    device = fme.get_device()
    weight = torch.randn(4, 3, 3, 3, device=device)
    contiguous = nn.Parameter(weight.clone())
    channels_last = nn.Parameter(weight.clone().to(memory_format=torch.channels_last))
    assert not channels_last.is_contiguous()
    optimizers = [Muon([p], [], lr=0.02) for p in (contiguous, channels_last)]
    for _ in range(2):
        grad = torch.randn_like(weight)
        contiguous.grad = grad.clone()
        channels_last.grad = grad.clone().to(memory_format=torch.channels_last)
        for optimizer in optimizers:
            optimizer.step()
    torch.testing.assert_close(channels_last.detach(), contiguous.detach())
    assert not torch.equal(contiguous.detach(), weight)


@pytest.mark.parametrize("shape", [(32, 8), (8, 32), (16, 4, 3, 3)])
def test_muon_match_rms_adamw_update_rms(shape: tuple[int, ...]):
    """From zero momentum with wd=0, match_rms_adamw scales the "original"
    step by 0.2 * sqrt(max(A, B)) / sqrt(max(1, A / B)) and gives an update
    RMS of about 0.2 * lr."""
    torch.manual_seed(0)
    lr = 0.01
    # zero weight: the parameter change is exactly the update
    weight = torch.zeros(shape, device=fme.get_device())
    grad = torch.randn_like(weight)
    deltas = {}
    for adjust_lr_fn in ["original", "match_rms_adamw"]:
        p = nn.Parameter(weight.clone())
        p.grad = grad.clone()
        Muon([p], [], lr=lr, adjust_lr_fn=adjust_lr_fn).step()
        deltas[adjust_lr_fn] = (p.detach() - weight).reshape(shape[0], -1)
    A, B = deltas["original"].shape
    ratio = 0.2 * math.sqrt(max(A, B)) / math.sqrt(max(1, A / B))
    torch.testing.assert_close(deltas["match_rms_adamw"], deltas["original"] * ratio)
    rms = deltas["match_rms_adamw"].pow(2).mean().sqrt().item()
    # Newton-Schulz singular values are only roughly 1 (in [0.5, 1.5])
    assert 0.6 * 0.2 * lr < rms < 1.2 * 0.2 * lr


def _state_without_adjust_lr_fn(model: nn.Module) -> dict[str, Any]:
    """A Muon optimizer state dict whose Muon group has no ``adjust_lr_fn``."""
    optimizer = Muon(
        [model.conv.weight, model.W_scale.weight],
        [model.conv.bias, model.norm.weight, model.norm.bias],
        lr=0.02,
        adamw_lr=1e-3,
    )
    for p in model.parameters():
        p.grad = torch.randn_like(p)
    optimizer.step()
    state = copy.deepcopy(optimizer.state_dict())
    del state["param_groups"][0]["adjust_lr_fn"]
    return state


def test_muon_loads_state_without_adjust_lr_fn():
    """A state saved without ``adjust_lr_fn`` loads with the default, and the
    next step uses its momentum buffers."""
    torch.manual_seed(0)
    model = _ConvNet().to(fme.get_device())
    saved = _state_without_adjust_lr_fn(model)
    assert saved["state"][0]["momentum_buffer"].shape == model.conv.weight.shape
    optimization = _build(model, _muon_config())
    optimization.load_state(
        {
            "optimizer_state_dict": saved,
            "scheduler_state_dict": optimization.scheduler.state_dict(),
            "gscaler_state_dict": None,
        }
    )
    assert optimization.optimizer.param_groups[0]["adjust_lr_fn"] is None
    expected = model.conv.weight.detach().clone()
    grad = torch.randn_like(expected)
    _reference_muon_step(
        expected,
        grad,
        saved["state"][0]["momentum_buffer"].clone(),
        lr=0.02,
        momentum=0.95,
        nesterov=True,
        weight_decay=0.0,
    )
    for p in model.parameters():
        p.grad = torch.randn_like(p)
    model.conv.weight.grad = grad
    optimization.optimizer.step()
    torch.testing.assert_close(model.conv.weight.detach(), expected)


def test_muon_bfloat16_without_nesterov_raises():
    """The Newton-Schulz kernel normalizes a bfloat16 input in place, which
    without Nesterov is the momentum buffer itself."""
    p = nn.Parameter(torch.randn(4, 6, dtype=torch.bfloat16))
    p.grad = torch.randn_like(p)
    optimizer = Muon([p], [], lr=0.02, nesterov=False)
    with pytest.raises(ValueError, match="bfloat16"):
        optimizer.step()


# ---- Spectral Muon tests ----


def _spectral_weight(
    groups: int = 1,
    modes: int = 4,
    out_channels: int = 8,
    in_channels: int = 8,
    dtype: torch.dtype = torch.float32,
) -> SpectralFilterParameter:
    """A conditional-SFNO-layout spectral weight (groups, modes, C_out, C_in, 2)."""
    return SpectralFilterParameter(
        torch.randn(
            groups,
            modes,
            out_channels,
            in_channels,
            2,
            device=fme.get_device(),
            dtype=dtype,
        ),
        in_dim=3,
        out_dim=2,
    )


class _SpectralModel(nn.Module):
    """Minimal model with a spectral filter weight and a regular weight."""

    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(8, 8)
        self.spectral_weight = _spectral_weight(1, 4, 8)
        self.bias = nn.Parameter(torch.zeros(8))

    def forward(self, x):
        h = self.linear(x)
        w = torch.view_as_complex(self.spectral_weight)
        # (batch, 8) -> (batch, 1, 4, 8) complex, matmul per mode, sum
        hc = h.cfloat().unsqueeze(1).unsqueeze(1).expand(-1, 1, 4, -1)
        out = torch.einsum("bgmi,gmoi->bgmo", hc, w)
        return h + out.real.sum(dim=(1, 2, 3)).unsqueeze(-1) + self.bias


def test_spectral_muon_grouping():
    """SpectralFilterParameter weights go to the spectral group with no config."""
    model = _SpectralModel().to(fme.get_device())
    optimization = _build(model, _muon_config())
    groups = optimization.optimizer.param_groups
    muon_group = groups[0]
    spectral_group = groups[1]
    adamw_group = groups[2]
    assert muon_group["use_muon"] is True
    assert muon_group["spectral"] is False
    assert spectral_group["use_muon"] is True
    assert spectral_group["spectral"] is True
    assert adamw_group["use_muon"] is False
    assert id(model.linear.weight) in {id(p) for p in muon_group["params"]}
    assert {id(p) for p in spectral_group["params"]} == {id(model.spectral_weight)}
    assert id(model.bias) in {id(p) for p in adamw_group["params"]}
    assert id(model.linear.bias) in {id(p) for p in adamw_group["params"]}


def test_spectral_muon_no_spectral_group_without_spectral_parameters():
    model = _ConvNet().to(fme.get_device())
    optimization = _build(model, _muon_config())
    assert [g["spectral"] for g in optimization.optimizer.param_groups] == [
        False,
        False,
    ]


def test_adamw_names_overrides_spectral_routing():
    model = _SpectralModel().to(fme.get_device())
    optimization = _build(model, _muon_config(adamw_names=["spectral_weight"]))
    groups = optimization.optimizer.param_groups
    assert [g["spectral"] for g in groups] == [False, False]
    adamw_group = next(g for g in groups if not g["use_muon"])
    assert id(model.spectral_weight) in {id(p) for p in adamw_group["params"]}


def test_spectral_muon_step_reduces_loss():
    torch.manual_seed(0)
    model = _SpectralModel().to(fme.get_device())
    optimization = _build(model, _muon_config())
    x = torch.randn(4, 8, device=fme.get_device())
    losses = _train_steps(model, optimization, x, n=3)
    assert losses[-1] < losses[0]


def test_complex_ns_produces_approximately_unitary():
    """The complex NS iteration should produce approximately unitary matrices."""
    torch.manual_seed(42)
    batch, m, n = 8, 16, 16
    G = torch.randn(batch, m, n, dtype=torch.complex64)
    result = fme_muon._zeropower_via_newtonschulz_complex(
        G,
        (fme_muon.DEFAULT_A, fme_muon.DEFAULT_B, fme_muon.DEFAULT_C),
        fme_muon.DEFAULT_NS_STEPS,
        fme_muon.EPS,
    )
    identity = torch.eye(n, dtype=torch.complex64).unsqueeze(0).expand(batch, -1, -1)
    product = result @ result.mH
    torch.testing.assert_close(product, identity, atol=0.4, rtol=0)


def test_complex_ns_tall_and_wide():
    """The complex NS handles both tall and wide matrices."""
    torch.manual_seed(0)
    for m, n in [(16, 8), (8, 16)]:
        G = torch.randn(4, m, n, dtype=torch.complex64)
        result = fme_muon._zeropower_via_newtonschulz_complex(
            G,
            (fme_muon.DEFAULT_A, fme_muon.DEFAULT_B, fme_muon.DEFAULT_C),
            fme_muon.DEFAULT_NS_STEPS,
            fme_muon.EPS,
        )
        assert result.shape == (4, m, n)
        small = min(m, n)
        if m <= n:
            product = result @ result.mH
        else:
            product = result.mH @ result
        identity = (
            torch.eye(small, dtype=torch.complex64).unsqueeze(0).expand(4, -1, -1)
        )
        torch.testing.assert_close(product, identity, atol=0.5, rtol=0)


def test_spectral_muon_rejects_unmarked_parameter():
    """A plain parameter passed as a spectral parameter raises: its matrix
    axes are unknown."""
    p = nn.Parameter(torch.randn(8, 8, 4, 5, 2))
    with pytest.raises(ValueError, match="SpectralFilterParameter"):
        Muon([nn.Parameter(torch.randn(3, 3))], [], lr=0.02, spectral_params=[p])


def test_spectral_muon_rejects_bfloat16():
    p = _spectral_weight(dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="float32"):
        Muon([nn.Parameter(torch.randn(3, 3))], [], lr=0.02, spectral_params=[p])


def _reference_spectral_muon_step(
    p: torch.Tensor,
    grad: torch.Tensor,
    momentum_buffer: torch.Tensor,
    lr: float,
    momentum: float,
    nesterov: bool,
    weight_decay: float,
) -> None:
    """One spectral Muon step (default adjust_lr_fn) on a real-stored
    (groups, modes, C_out, C_in, 2) weight, orthogonalizing one mode at a
    time, in place."""
    momentum_buffer.lerp_(grad, 1 - momentum)
    update = grad.lerp(momentum_buffer, momentum) if nesterov else momentum_buffer
    update = torch.view_as_complex(update.contiguous())
    ortho = torch.empty_like(update)
    for g in range(update.shape[0]):
        for m in range(update.shape[1]):
            ortho[g, m] = fme_muon._zeropower_via_newtonschulz_complex(
                update[g, m].unsqueeze(0),
                (fme_muon.DEFAULT_A, fme_muon.DEFAULT_B, fme_muon.DEFAULT_C),
                fme_muon.DEFAULT_NS_STEPS,
                fme_muon.EPS,
            )[0]
    c_out, c_in = update.shape[-2:]
    p.mul_(1 - lr * weight_decay)
    p.add_(torch.view_as_real(ortho), alpha=-lr * max(1, c_out / c_in) ** 0.5)


@pytest.mark.parametrize("nesterov", [True, False])
def test_spectral_muon_matches_reference_step(nesterov: bool):
    """The optimizer applies momentum, Nesterov, weight decay and the
    per-mode complex update to tall and wide spectral weights over several
    steps, keeping momentum buffers in the parameter's shape."""
    torch.manual_seed(0)
    lr, momentum, weight_decay, n_steps = 0.02, 0.9, 0.1, 4
    params = [_spectral_weight(2, 3, 6, 4), _spectral_weight(1, 4, 4, 6)]
    ref_params = [p.detach().clone() for p in params]
    ref_bufs = [torch.zeros_like(p) for p in ref_params]
    optimizer = Muon(
        [],
        [],
        lr=lr,
        momentum=momentum,
        nesterov=nesterov,
        weight_decay=weight_decay,
        spectral_params=params,
    )
    for _ in range(n_steps):
        grads = [torch.randn_like(p) for p in ref_params]
        for p, g in zip(params, grads):
            p.grad = g.clone()
        optimizer.step()
        for p, g, buf in zip(ref_params, grads, ref_bufs):
            _reference_spectral_muon_step(
                p, g, buf, lr, momentum, nesterov, weight_decay
            )
    for p, ref, ref_buf in zip(params, ref_params, ref_bufs):
        buf = optimizer.state[p]["momentum_buffer"]
        assert buf.shape == p.shape
        torch.testing.assert_close(buf, ref_buf)
        torch.testing.assert_close(p.detach(), ref)


def _spectral_step(param: SpectralFilterParameter, grad: torch.Tensor, lr: float):
    with torch.no_grad():
        fme_muon.spectral_muon(
            [param],
            [grad],
            [torch.zeros_like(param)],
            lr=lr,
            weight_decay=0.0,
            momentum=0.0,
            nesterov=False,
            ns_coefficients=(
                fme_muon.DEFAULT_A,
                fme_muon.DEFAULT_B,
                fme_muon.DEFAULT_C,
            ),
            ns_steps=fme_muon.DEFAULT_NS_STEPS,
            eps=fme_muon.EPS,
            adjust_lr_fn=None,
        )


@pytest.mark.parametrize(
    "layout",
    [
        # conditional SFNO: (groups, modes, C_out, C_in, 2)
        dict(shape=(2, 3, 4, 6, 2), in_dim=3, out_dim=2, dtype=torch.float32),
        # more outputs than inputs, e.g. LoRA B or an attention input layer
        dict(shape=(2, 3, 6, 4, 2), in_dim=3, out_dim=2, dtype=torch.float32),
        dict(shape=(2, 4, 6, 3), in_dim=1, out_dim=2, dtype=torch.complex64),
        # modulus/makani SFNO: (C_in, C_out, modes_lat, modes_lon, 2)
        dict(shape=(6, 4, 2, 3, 2), in_dim=0, out_dim=1, dtype=torch.float32),
        # complex makani SFNO: (groups, C_in, C_out, modes_lat, modes_lon)
        dict(shape=(2, 6, 4, 3, 2), in_dim=1, out_dim=2, dtype=torch.complex64),
    ],
)
def test_spectral_muon_orthogonalizes_each_mode_independently(layout):
    """Each (C_out, C_in) matrix along the declared axes is orthogonalized on
    its own, matching a per-matrix complex Newton-Schulz, even when matrix
    magnitudes differ by orders of magnitude."""
    torch.manual_seed(0)
    device = fme.get_device()
    in_dim, out_dim = layout["in_dim"], layout["out_dim"]
    param = SpectralFilterParameter(
        torch.randn(layout["shape"], device=device, dtype=layout["dtype"]),
        in_dim=in_dim,
        out_dim=out_dim,
    )
    original = param.detach().clone()
    grad = torch.randn_like(param)
    as_complex = (
        (lambda t: t) if param.is_complex() else (lambda t: torch.view_as_complex(t))
    )
    # matrices as (..., C_out, C_in), complex
    grad_matrices = as_complex(grad).movedim((out_dim, in_dim), (-2, -1))
    batch_shape = grad_matrices.shape[:-2]
    scales = 10.0 ** torch.arange(batch_shape.numel(), device=device).reshape(
        batch_shape
    )
    grad_matrices = grad_matrices * scales[..., None, None]
    grad_complex = grad_matrices.movedim((-2, -1), (out_dim, in_dim))
    grad = grad_complex if param.is_complex() else torch.view_as_real(grad_complex)
    c_out, c_in = grad_matrices.shape[-2:]
    lr = 0.1
    _spectral_step(param, grad.contiguous(), lr)
    adjusted_lr = fme_muon._adjust_lr(lr, None, torch.Size([c_out, c_in]))
    step = as_complex((original - param.detach()) / adjusted_lr)
    step_matrices = step.movedim((out_dim, in_dim), (-2, -1))
    for index in np.ndindex(*batch_shape):
        expected = fme_muon._zeropower_via_newtonschulz_complex(
            grad_matrices[index][None],
            (fme_muon.DEFAULT_A, fme_muon.DEFAULT_B, fme_muon.DEFAULT_C),
            fme_muon.DEFAULT_NS_STEPS,
            fme_muon.EPS,
        )[0]
        actual = step_matrices[index]
        torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)
        singular_values = torch.linalg.svdvals(actual)
        assert singular_values.min() > 0.5
        assert singular_values.max() < 1.3


@pytest.mark.parametrize("complex_storage", [False, True])
def test_spectral_muon_match_rms_adamw_targets_real_element_rms(complex_storage):
    """With match_rms_adamw, each real element of the spectral update has the
    same RMS (0.2 * lr) the rule gives a real Muon update, whether the weight
    is stored as a real view or as a complex tensor."""
    torch.manual_seed(0)
    channels, lr = 16, 0.1
    rms = {}
    for kind in ("spectral", "real"):
        if kind == "spectral":
            data = torch.randn(1, 8, channels, channels, 2, device=fme.get_device())
            if complex_storage:
                data = torch.view_as_complex(data)
            param: torch.Tensor = SpectralFilterParameter(data, in_dim=3, out_dim=2)
        else:
            param = nn.Parameter(
                torch.randn(channels, channels, device=fme.get_device())
            )
        original = param.detach().clone()
        param.grad = torch.randn_like(param)
        kwargs: dict[str, Any] = dict(
            lr=lr, momentum=0.0, nesterov=False, adjust_lr_fn="match_rms_adamw"
        )
        if kind == "spectral":
            optimizer = Muon(
                [nn.Parameter(torch.randn(3, 3))], [], spectral_params=[param], **kwargs
            )
        else:
            optimizer = Muon([param], [], **kwargs)
        optimizer.step()
        delta = param.detach() - original
        if delta.is_complex():
            delta = torch.view_as_real(delta)
        rms[kind] = delta.pow(2).mean().sqrt().item() / lr
    assert rms["spectral"] == pytest.approx(rms["real"], rel=0.1)
    assert rms["spectral"] == pytest.approx(0.2, rel=0.25)


def test_muon_loads_state_saved_without_spectral_flag():
    """Optimizer state saved before the spectral group existed (no "spectral"
    key in its param groups) loads and steps for a model without spectral
    weights."""
    torch.manual_seed(0)
    config = _muon_config()
    model = _ConvNet().to(fme.get_device())
    optimization = _build(model, config)
    _train_steps(model, optimization, _data(), n=2)
    saved_state = copy.deepcopy(optimization.get_state())
    for group in saved_state["optimizer_state_dict"]["param_groups"]:
        del group["spectral"]

    model2 = _ConvNet().to(fme.get_device())
    model2.load_state_dict(model.state_dict())
    optimization2 = _build(model2, config)
    optimization2.load_state(saved_state)
    _train_steps(model2, optimization2, _data(), n=1)


@pytest.mark.parametrize("finetune", [False, True])
def test_load_pre_spectral_state_into_spectral_model_raises(finetune: bool):
    """A two-group state saved before spectral weights were routed to their own
    group cannot be resumed by a model with SpectralFilterParameter weights."""
    model = _SpectralModel().to(fme.get_device())
    optimization = _build(model, _muon_config(adamw_names=["spectral_weight"]))
    _train_steps(model, optimization, torch.randn(4, 8, device=fme.get_device()), 1)
    saved_state = copy.deepcopy(optimization.get_state())
    for group in saved_state["optimizer_state_dict"]["param_groups"]:
        del group["spectral"]

    optimization2 = _build(_SpectralModel().to(fme.get_device()), _muon_config())
    with pytest.raises(ValueError, match="predates the spectral Muon group"):
        if finetune:
            optimization2.load_optimizer_state_for_finetuning(saved_state)
        else:
            optimization2.load_state(saved_state)


def test_spectral_muon_state_round_trip():
    torch.manual_seed(0)
    config = _muon_config()
    model = _SpectralModel().to(fme.get_device())
    optimization = _build(model, config)
    x = torch.randn(4, 8, device=fme.get_device())
    _train_steps(model, optimization, x, n=2)
    saved_state = copy.deepcopy(optimization.get_state())
    saved_model = copy.deepcopy(model.state_dict())
    _train_steps(model, optimization, x, n=2)

    model2 = _SpectralModel().to(fme.get_device())
    model2.load_state_dict(saved_model)
    optimization2 = _build(model2, config)
    optimization2.load_state(saved_state)
    _train_steps(model2, optimization2, x, n=2)

    for (name, p1), p2 in zip(model.state_dict().items(), model2.state_dict().values()):
        torch.testing.assert_close(p1, p2, msg=name)


@pytest.mark.parametrize("optimizer_type", ["Adam", "AdamW"])
def test_adam_keeps_foreach_default_with_spectral_parameters(optimizer_type):
    """torch would fall back to its per-tensor loop for a model containing a
    Parameter subclass; the build restores the foreach default."""
    model = _SpectralModel().to(fme.get_device())
    optimization = _build(model, OptimizationConfig(optimizer_type=optimizer_type))
    expected = fme.get_device().type == "cuda"
    assert optimization.optimizer.defaults["foreach"] is expected


@pytest.mark.parametrize("optimizer_type", ["Adam", "AdamW"])
def test_adam_keeps_foreach_default_with_muon_weight_parameters(optimizer_type):
    """A MuonWeightParameter is a Parameter subclass too, so the build restores
    the foreach default for it."""
    model = nn.Module()
    model.weight = MuonWeightParameter(torch.randn(5, 2, 4), dims=((0,), (2,)))
    model = model.to(fme.get_device())
    optimization = _build(model, OptimizationConfig(optimizer_type=optimizer_type))
    expected = fme.get_device().type == "cuda"
    assert optimization.optimizer.defaults["foreach"] is expected


@pytest.mark.parametrize("optimizer_type", ["Adam", "AdamW"])
def test_adam_resume_keeps_fresh_foreach(optimizer_type):
    """A checkpoint saved without the foreach default (e.g. before spectral
    weights were tagged) must not switch a resumed run back to torch's
    per-tensor loop: load_state keeps the freshly-built foreach."""
    torch.manual_seed(0)
    model = _SpectralModel().to(fme.get_device())
    saved_config = OptimizationConfig(
        optimizer_type=optimizer_type, kwargs={"foreach": None}
    )
    saved_optimization = _build(model, saved_config)
    x = torch.randn(4, 8, device=fme.get_device())
    _train_steps(model, saved_optimization, x, 1)
    saved_state = copy.deepcopy(saved_optimization.get_state())
    assert saved_state["optimizer_state_dict"]["param_groups"][0]["foreach"] is None

    optimization = _build(model, OptimizationConfig(optimizer_type=optimizer_type))
    fresh = optimization.optimizer.param_groups[0]["foreach"]
    assert fresh is (fme.get_device().type == "cuda")
    optimization.load_state(saved_state)
    assert optimization.optimizer.param_groups[0]["foreach"] is fresh
    assert len(optimization.optimizer.state) > 0


def test_adam_foreach_with_spectral_parameters_steps():
    torch.manual_seed(0)
    model = _SpectralModel().to(fme.get_device())
    optimization = _build(
        model, OptimizationConfig(optimizer_type="Adam", kwargs={"foreach": True})
    )
    assert optimization.optimizer.defaults["foreach"] is True
    original = model.spectral_weight.detach().clone()
    _train_steps(model, optimization, torch.randn(4, 8, device=fme.get_device()), 1)
    assert isinstance(model.spectral_weight, SpectralFilterParameter)
    assert not torch.equal(model.spectral_weight.detach(), original)
