# ruff: noqa: E501
"""1deg UFS + ERA5 joint stage for the SamudrACE2 weights with the two-stage recipe's second stage (Troy 2026-12-11).

The SamudrACE2 weights must be the starting point, but every arm trained with the one-stage helical recipe
(make_joint_config.py) stalls its SST warming after 2008, while the earlier atmosphere held the replay trends with the
FTO-then-joint recipe of ../2026-11-19-1deg-ufs-era5-coupled-jointpairs (ftjoint-o3e5-a3e6: 12 epochs, objective
weights 1:1:1, ocean 3e-5 with a linear warm-up then constant, atmosphere 3e-6 with a warm-up then cosine to zero).
This config is ufs1deg-era5-samudrace2-jointpairs-ufssst.yaml (SamudrACE2 components, uncoupled atmosphere batches over
the replay SST, same data) with only the epoch count, objective weights and optimization block of that recipe.
The ocean starts from the FTO stage (launch-fto.sh), mounted at /ocean_ckpt.tar.

    python make_ftjoint_config.py <constant_unaccounted_heating in W/m2> [training seed, default 0]

Seeds 1-3 (Troy 2026-12-11) repeat the joint stage from the same FTO ocean with only the training seed changed.
"""

import copy
import pathlib
import sys

import yaml

HERE = pathlib.Path(__file__).resolve().parent
BASE = HERE / "ufs1deg-era5-samudrace2-jointpairs-ufssst.yaml"
RECIPE = (
    HERE.parent
    / "2026-11-19-1deg-ufs-era5-coupled-jointpairs/ufs1deg-era5-ace2p5cm4-jointpairs-ftjoint-o3e5-a3e6-uhm2p76-ufssst.yaml"
)
NAME = "ufs1deg-era5-samudrace2-jointpairs-ftjoint-ufssst"
uh = round(float(sys.argv[1]), 2)
assert -6.0 < uh < 0.0, uh
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
if seed:
    NAME = f"{NAME}-seed{seed}"

cfg = yaml.safe_load(BASE.read_text())
recipe = yaml.safe_load(RECIPE.read_text())
for key in ("max_epochs", "optimization"):
    cfg[key] = copy.deepcopy(recipe[key])
cfg["stepper_training"]["objective_per_batch"] = copy.deepcopy(
    recipe["stepper_training"]["objective_per_batch"]
)
corrector = cfg["stepper"]["ocean"]["stepper"]["step"]["config"]["corrector"]
corrector["config"]["ocean_heat_content_correction"]["constant_unaccounted_heating"] = (
    uh
)
assert cfg["seed"] == 0
cfg["seed"] = seed
(HERE / f"{NAME}.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
resume = copy.deepcopy(cfg)
resume_base = yaml.safe_load(
    (HERE / "ufs1deg-era5-samudrace2-jointpairs-ufssst-resume.yaml").read_text()
)
for key in resume_base:
    if key not in cfg or (
        resume_base[key] != yaml.safe_load(BASE.read_text()).get(key)
        and key not in ("max_epochs", "optimization", "stepper_training", "stepper")
    ):
        resume[key] = copy.deepcopy(resume_base[key])
(HERE / f"{NAME}-resume.yaml").write_text(yaml.safe_dump(resume, sort_keys=False))
print("wrote", NAME, "constant", uh, "epochs", cfg["max_epochs"])
