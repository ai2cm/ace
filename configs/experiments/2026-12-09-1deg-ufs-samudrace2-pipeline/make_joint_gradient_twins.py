# ruff: noqa: E501
"""Joint-stage twins of seed 0 that separate the two ways joint batches train the atmosphere (2026-12-14).

The joint-pairs stage removes the atmosphere's tropical cyclones in the early training years; alternating
training and a frozen atmosphere do not. A joint batch reaches the atmosphere two ways: the atmosphere's own
step loss at day 5, 10, 15 or 20 of the coupled rollout, and the ocean step loss across the pair's edge.
Each twin is ufs1deg-era5-samudrace2-jointpairs-ftjoint-ufssst.yaml (seed 0) with one of them removed:
  -nocrossgrad   stepper_training.joint_ablation: no_cross_gradient    (ocean loss does not reach the atmosphere)
  -noatmloss     stepper_training.joint_ablation: no_atmosphere_loss   (no atmosphere step loss in joint batches)

    python make_joint_gradient_twins.py
"""

import pathlib

import yaml

HERE = pathlib.Path(__file__).resolve().parent
BASE = "ufs1deg-era5-samudrace2-jointpairs-ftjoint-ufssst"
for tag, ablation in (
    ("nocrossgrad", "no_cross_gradient"),
    ("noatmloss", "no_atmosphere_loss"),
):
    for suffix in ("", "-resume"):
        cfg = yaml.safe_load((HERE / f"{BASE}{suffix}.yaml").read_text())
        assert cfg["seed"] == 0
        assert all(
            opt["use_gradient_accumulation"] for opt in cfg["optimization"].values()
        )
        cfg["stepper_training"]["joint_ablation"] = ablation
        (HERE / f"{BASE}-{tag}{suffix}.yaml").write_text(
            yaml.safe_dump(cfg, sort_keys=False)
        )
print("wrote 4 configs")
