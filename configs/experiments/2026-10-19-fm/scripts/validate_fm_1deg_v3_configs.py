"""Check the 1deg FM v3 run configs (create_fm_1deg_v3_jobs.py) on CPU,
without the stats files or the training data.

1. Every config parses strictly into TrainConfig (as
   `python -m fme.ace.validate_config` does), and its normalization block
   into NetworkAndLossNormalizationConfig with every block per-cell.
2. The Swin LR schedule, stepped through torch's SequentialLR for the first 3
   epochs: LR 1e-6 in epoch 1, 5.05e-5 in epoch 2, 1e-4 from epoch 3 on.
3. The Swin s0 builder, built at 180 x 360 with the step config's channel
   counts, runs one forward and backward pass on a batch of 2.

Usage:
    FME_FORCE_CPU=1 python validate_fm_1deg_v3_configs.py
"""

import pathlib
import sys
import time

import dacite
import numpy as np
import torch
import yaml

# This checkout's fme, not whichever one the environment has installed.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[4]))
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from create_fm_1deg_v3_jobs import (  # noqa: E402
    ITERATIONS_PER_EPOCH,
    SWIN_ARCHS,
    Run,
    runs,
)

from fme.ace.train.train_config import TrainConfig  # noqa: E402
from fme.core.coordinates import (  # noqa: E402
    HybridSigmaPressureCoordinate,
    LatLonCoordinates,
)
from fme.core.dataset_info import DatasetInfo  # noqa: E402
from fme.core.labels import BatchLabels  # noqa: E402
from fme.core.normalizer import NetworkAndLossNormalizationConfig  # noqa: E402
from fme.core.registry import ModuleSelector  # noqa: E402
from fme.core.step.single_module import SingleModuleStepConfig  # noqa: E402

STRICT = dacite.Config(strict=True)
LR = 1e-4
N_LAT, N_LON = 180, 360
BATCH = 2


def load(run: Run) -> dict:
    return yaml.safe_load(run.path.read_text())


def check_parse(run: Run) -> None:
    cfg = load(run)
    dacite.from_dict(TrainConfig, cfg, config=STRICT)
    normalization = dacite.from_dict(
        NetworkAndLossNormalizationConfig,
        cfg["stepper"]["step"]["config"]["normalization"],
        config=STRICT,
    )
    blocks = [normalization.network, normalization.loss, normalization.residual]
    assert normalization.grouped is not None
    blocks += list(normalization.grouped.groups.values())
    assert all(block is not None and block.per_grid_cell for block in blocks)


def check_schedule(cfg: dict) -> None:
    scheduler_cfg = cfg["optimization"]["scheduler"]
    assert all(s["step_each_iteration"] for s in scheduler_cfg["schedulers"])
    param = torch.nn.Parameter(torch.zeros(1))
    optimizer = torch.optim.SGD([param], lr=LR)
    schedulers = [
        getattr(torch.optim.lr_scheduler, s["type"])(optimizer, **s["kwargs"])
        for s in scheduler_cfg["schedulers"]
    ]
    sequential = torch.optim.lr_scheduler.SequentialLR(
        optimizer, schedulers, milestones=scheduler_cfg["milestones"]
    )
    lrs = []
    for _ in range(3 * ITERATIONS_PER_EPOCH):
        lrs.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        sequential.step()
    lrs_by_epoch = np.array(lrs).reshape(3, ITERATIONS_PER_EPOCH)
    for epoch, expected in enumerate((0.01 * LR, 0.505 * LR, LR)):
        assert np.allclose(lrs_by_epoch[epoch], expected), (epoch, expected)
    print(
        f"  schedule: LR {lrs_by_epoch[0, 0]:.3g}, {lrs_by_epoch[1, 0]:.3g}, "
        f"{lrs_by_epoch[2, 0]:.3g} in epochs 1, 2, 3 "
        f"({ITERATIONS_PER_EPOCH} iterations each); milestones "
        f"{scheduler_cfg['milestones']}"
    )


def check_swin_forward(cfg: dict) -> None:
    step_cfg = cfg["stepper"]["step"]["config"]
    step = dacite.from_dict(SingleModuleStepConfig, step_cfg, config=STRICT)
    assert step.global_mean_removal is not None
    extra = step.global_mean_removal.build(step.in_names).extra_channel_names
    n_in = len(step.in_names) + len(extra)
    if step.include_channel_mask_inputs:
        n_in *= 2
    n_out = len(step.out_names)
    labels = sorted(cfg["train_loader"]["label_sampling"]["weights"])
    dataset_info = DatasetInfo(
        horizontal_coordinates=LatLonCoordinates(
            lat=torch.linspace(-89.5, 89.5, N_LAT),
            lon=torch.arange(N_LON) + 0.5,
        ),
        vertical_coordinate=HybridSigmaPressureCoordinate(
            ak=torch.linspace(0, 1000, 9), bk=torch.linspace(0, 1, 9)
        ),
        all_labels=set(labels),
    )
    module = ModuleSelector(**step_cfg["builder"]).build(n_in, n_out, dataset_info)
    n_params = sum(p.numel() for p in module.torch_module.parameters())
    x = torch.randn(BATCH, n_in, N_LAT, N_LON)
    batch_labels = BatchLabels.new_from_set(set(labels), n_samples=BATCH, device="cpu")
    start = time.time()
    out = module(x, labels=batch_labels)
    assert out.shape == (BATCH, n_out, N_LAT, N_LON), out.shape
    out.square().mean().backward()
    grads = [p.grad for p in module.torch_module.parameters() if p.requires_grad]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)
    print(
        f"  Swin: {n_params / 1e6:.1f}M parameters; in {tuple(x.shape)} -> out "
        f"{tuple(out.shape)}; forward + backward in {time.time() - start:.0f} s"
    )


def main() -> None:
    all_runs = runs()
    print("1. Strict TrainConfig + normalization parse:")
    for run in all_runs:
        check_parse(run)
    print(f"  {len(all_runs)} configs parse; every normalization block per-cell")
    print("2. Swin LR schedule:")
    for arch in SWIN_ARCHS:
        check_schedule(load(Run(arch, 0)))
    print("3. Swin builder at 180 x 360:")
    for arch in SWIN_ARCHS:
        check_swin_forward(load(Run(arch, 0)))
    print("OK")


if __name__ == "__main__":
    main()
