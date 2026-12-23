# ruff: noqa: E501
"""Seed-0 joint stage with random-CO2 uncoupled atmosphere batches (2026-12-17).

ufs1deg-era5-samudrace2-jointpairs-ftjoint-ufssst.yaml (FTO then joint pairs on the SamudrACE2 weights) with one
change: the uncoupled atmosphere batches are read from the CM4-like AM4 random-CO2 stores, the loader of the CM4
recipe (configs/experiments/cm4_1pct_46to125_piC_156to235/coupled_randco2ft_x4), instead of ERA5 over the replay
SST. In those stores CO2 carries no information about the year. Objective weights (1:1:1), optimizers, schedules
and the coupled UFS + ERA5 batches are unchanged.

    python make_randco2_config.py
    VARIANT=ftjoint-randco2 OTAG=samudrace2-o2a2-fto-then OCEAN_DS=<FTO results> ./launch-joint.sh
"""

import copy
import pathlib

import yaml

HERE = pathlib.Path(__file__).resolve().parent
BASE = "ufs1deg-era5-samudrace2-jointpairs-ftjoint-ufssst"
NAME = "ufs1deg-era5-samudrace2-jointpairs-ftjoint-randco2"
X4 = (
    HERE.parent / "cm4_1pct_46to125_piC_156to235/coupled_randco2ft_x4/train-config.yaml"
)

base = yaml.safe_load((HERE / f"{BASE}.yaml").read_text())
x4 = yaml.safe_load(X4.read_text())
assert base["seed"] == 0
# same atmosphere inputs and outputs as the CM4 recipe, so its uncoupled loader serves this stepper
for key in ("in_names", "out_names", "next_step_forcing_names"):
    assert (
        base["stepper"]["atmosphere"]["stepper"]["step"]["config"][key]
        == x4["stepper"]["atmosphere"]["stepper"]["step"]["config"][key]
    ), key

cfg = copy.deepcopy(base)
loader = cfg["train_loader_uncoupled_atmosphere"]
loader["dataset"] = copy.deepcopy(x4["train_loader_uncoupled_atmosphere"]["dataset"])
for suffix in ("", "-resume"):
    out = copy.deepcopy(cfg)
    if suffix:
        out["resume_results"] = {
            "existing_dir": "/existing-results",
            "resume_wandb": True,
        }
    (HERE / f"{NAME}{suffix}.yaml").write_text(yaml.safe_dump(out, sort_keys=False))
print("wrote", NAME)
