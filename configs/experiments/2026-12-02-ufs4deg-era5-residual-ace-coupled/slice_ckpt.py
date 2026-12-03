"""Rewrite a coupled checkpoint without some of the ocean's variables.

The remaining input and output channels are matched by name
(ParameterInitializationConfig.match_channels_by_name), and one ocean step of
the rewritten and original models is compared on synthetic input.

    python slice_ckpt.py <in ckpt> <out ckpt> name [name ...]
"""

import copy
import sys

import torch

from fme.ace.stepper import Stepper, StepperConfig
from fme.ace.stepper.parameter_init import ParameterInitializationConfig
from fme.core.step.args import StepArgs

src, dst, drop = sys.argv[1], sys.argv[2], sys.argv[3:]
ck = torch.load(src, map_location="cpu", weights_only=False)
ocean_state = ck["stepper"]["ocean_state"]
old = Stepper.from_state(ocean_state)


def edit(cfg_step):
    c = cfg_step["config"]
    n_in_old = len(c["in_names"])
    for key in (
        "in_names",
        "out_names",
        "next_step_forcing_names",
        "prescribed_prognostic_names",
    ):
        if key in c and c[key]:
            c[key] = [n for n in c[key] if n not in drop]
    corr = c.get("corrector", {}).get("config", {})
    sif = corr.get("sea_ice_fraction_correction") or {}
    if sif.get("zero_where_ice_free_names"):
        sif["zero_where_ice_free_names"] = [
            n for n in sif["zero_where_ice_free_names"] if n not in drop
        ]
    if corr.get("force_positive_names"):
        corr["force_positive_names"] = [
            n for n in corr["force_positive_names"] if n not in drop
        ]
    b = c["builder"]["config"]
    if b.get("input_hidden_channels") is None:
        b["input_hidden_channels"] = n_in_old * b.get("upscale_factor", 4)
    return n_in_old


new_cfg = copy.deepcopy(ocean_state["config"])
n_in_old = edit(new_cfg["step"])
config = StepperConfig.from_state(new_cfg)
initializer = ParameterInitializationConfig(
    weights_path="unused", match_channels_by_name=True
).build(
    load_weights_and_history=lambda _: (
        [m.state_dict() for m in old.modules],
        old.training_history,
    ),
    load_channel_names=lambda _: old.module_channel_names,
)
new = config.get_stepper(
    dataset_info=old.training_dataset_info, parameter_initializer=initializer
)
n_old = sum(p.numel() for m in old.modules for p in m.parameters())
n_new = sum(p.numel() for m in new.modules for p in m.parameters())
n_out_old = len(ocean_state["config"]["step"]["config"]["out_names"])
n_in_new = len(new_cfg["step"]["config"]["in_names"])
n_out_new = len(new_cfg["step"]["config"]["out_names"])
print(
    f"inputs {n_in_old} -> {n_in_new}, outputs {n_out_old} -> {n_out_new}, "
    f"parameters {n_old} -> {n_new}"
)

# one-step comparison on synthetic input, fields drawn in normalized space
old_in = ocean_state["config"]["step"]["config"]["in_names"]
norm = old.normalizer
torch.manual_seed(0)
shape = (2, *old.training_dataset_info.img_shape)
data = {
    n: norm.means[n].cpu() + norm.stds[n].cpu() * torch.randn(shape) for n in old_in
}
old.set_eval()
new.set_eval()


def run(stepper, d):
    names = list(stepper._step_obj.config.in_names)
    with torch.no_grad():
        return stepper.step(
            StepArgs(
                input={n: d[n] for n in names},
                next_step_input_data={n: d[n] for n in names},
                labels=None,
            )
        ).output


for label, value in (
    ("dropped inputs at their mean", None),
    ("dropped inputs at zero (the placeholder)", 0.0),
):
    d = dict(data)
    for n in drop:
        if n in d:
            d[n] = torch.full(shape, float(norm.means[n]) if value is None else value)
    a, b = run(old, d), run(new, d)
    worst = ("", 0.0)
    rel = []
    for n in b:
        diff = a[n] - b[n]
        m = torch.isfinite(diff)
        if not m.any():
            continue
        r = (
            float(diff[m].abs().max() / norm.stds[n].cpu())
            if n in norm.stds
            else float("nan")
        )
        rel.append(float(diff[m].pow(2).mean().sqrt() / norm.stds[n].cpu()))
        if r > worst[1]:
            worst = (n, r)
    print(
        f"{label}: rms difference over kept outputs, in standard deviations: "
        f"mean {sum(rel) / len(rel):.2e}, max {max(rel):.2e}; "
        f"largest single-cell difference {worst[1]:.2e} sd ({worst[0]})"
    )

ck2 = copy.deepcopy({k: v for k, v in ck.items() if k != "stepper"})
ck2["stepper"] = copy.deepcopy(ck["stepper"])
ck2["stepper"]["ocean_state"] = new.get_state()
edit(ck2["stepper"]["config"]["ocean"]["stepper"]["step"])
ck2.pop("ema", None)
torch.save(ck2, dst)
print("wrote", dst)
