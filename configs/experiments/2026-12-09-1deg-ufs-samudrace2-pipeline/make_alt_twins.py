# ruff: noqa: E501
"""Three-epoch one-change twins of the alternating stage 2 (seed 0), tropical-cyclone loss test (2026-12-18).

Alternating keeps the atmosphere's tropical cyclones (dip at epoch 1, recovered by epoch 3); every run on the
joint-pairs config loses them by epoch 3, whatever its batch types, atmosphere lead or optimizer. The settings of
the joint-pairs config not yet tested on their own are swapped into ufs1deg-era5-samudrace2-fto-then-alt.yaml:
  alt-ncs4       n_coupled_steps 4 instead of 8; the ocean's stochastic last-step schedule is cut to 1-4 steps
                 (probabilities renormalized) because it cannot exceed the rollout
  alt-ocean4all  the ocean loss of the joint-pairs config: n_steps 4, every step optimized; n_coupled_steps stays 8
Both: max_epochs 3 (the scheduler counts iterations, so the learning-rate path is that of the 12-epoch run).

    python make_alt_twins.py
"""

import copy
import pathlib

import yaml

HERE = pathlib.Path(__file__).resolve().parent
alt = yaml.safe_load((HERE / "ufs1deg-era5-samudrace2-fto-then-alt.yaml").read_text())
joint = yaml.safe_load(
    (HERE / "ufs1deg-era5-samudrace2-jointpairs-ftjoint-ufssst.yaml").read_text()
)
assert alt["seed"] == 0 and alt["stepper_training"]["n_coupled_steps"] == 8

ncs4 = copy.deepcopy(alt)
ncs4["stepper_training"]["n_coupled_steps"] = joint["stepper_training"][
    "n_coupled_steps"
]
outcomes = [
    o
    for o in ncs4["stepper_training"]["ocean"]["n_steps"]["outcomes"]
    if o["steps"] <= 4
]
total = sum(o["probability"] for o in outcomes)
for o in outcomes:
    o["probability"] = o["probability"] / total
ncs4["stepper_training"]["ocean"]["n_steps"]["outcomes"] = outcomes

ocean4all = copy.deepcopy(alt)
for key in ("n_steps", "optimize_last_step_only"):
    ocean4all["stepper_training"]["ocean"][key] = joint["stepper_training"]["ocean"][
        key
    ]

for tag, cfg in (("alt-ncs4", ncs4), ("alt-ocean4all", ocean4all)):
    cfg["max_epochs"] = 3
    (HERE / f"ufs1deg-era5-samudrace2-fto-then-{tag}.yaml").write_text(
        yaml.safe_dump(cfg, sort_keys=False)
    )
print("wrote 2 configs")
