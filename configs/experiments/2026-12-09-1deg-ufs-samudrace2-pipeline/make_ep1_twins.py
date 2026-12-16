# ruff: noqa: E501
"""One-epoch twins of the seed-0 joint stage between joint pairs and alternating (2026-12-16).

The joint-pairs stage removes the atmosphere's tropical cyclones in the low-CO2 years and has done so by the
end of epoch 1; alternating training (objective_per_batch {atmosphere, ocean}, one shared optimizer) keeps them.
Each twin is ufs1deg-era5-samudrace2-jointpairs-ftjoint-ufssst.yaml (seed 0), max_epochs 1, with one of the two
differences to the alternating recipe (ufs1deg-era5-samudrace2-fto-then-alt.yaml) swapped in:
  -sharedopt1ep   the alternating recipe's single optimization block (one AdamW over both components) in place
                  of the per-component optimizers; batches unchanged (ocean / joint / uncoupled atmosphere)
  -shortlead1ep   objective_per_batch {ocean: 1, atmosphere: 1}: the atmosphere is trained on its own schedule's
                  step loss in coupled batches (1-80 steps, last step) instead of joint pairs, and there are no
                  uncoupled atmosphere batches; per-component optimizers and the ocean schedule unchanged

    python make_ep1_twins.py
"""

import copy
import pathlib

import yaml

HERE = pathlib.Path(__file__).resolve().parent
BASE = "ufs1deg-era5-samudrace2-jointpairs-ftjoint-ufssst"
base = yaml.safe_load((HERE / f"{BASE}.yaml").read_text())
alt = yaml.safe_load((HERE / "ufs1deg-era5-samudrace2-fto-then-alt.yaml").read_text())
assert base["seed"] == 0 and alt["seed"] == 0
assert base["stepper"] == alt["stepper"]
assert base["stepper_training"]["atmosphere"] == alt["stepper_training"]["atmosphere"]

shared = copy.deepcopy(base)
shared["optimization"] = copy.deepcopy(alt["optimization"])
shared["max_epochs"] = 1

short = copy.deepcopy(base)
training = short["stepper_training"]
training["objective_per_batch"] = {"ocean": 1.0, "atmosphere": 1.0}
del training["joint_pairs"], training["uncoupled_atmosphere"]
del short["train_loader_uncoupled_atmosphere"]
short["max_epochs"] = 1

for tag, cfg in (("sharedopt1ep", shared), ("shortlead1ep", short)):
    (HERE / f"{BASE}-{tag}.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
print("wrote 2 configs")
