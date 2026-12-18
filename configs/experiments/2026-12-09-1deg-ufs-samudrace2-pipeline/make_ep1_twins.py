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
  -jointshortlead1ep   joint pairs kept, but at the short atmosphere leads of the atmosphere schedule: pairs
                  [1, 1] x12, [1, 2] x4, [1, 4] x2, [1, 12], [1, 20] (drawn 0.6 / 0.2 / 0.1 / 0.05 / 0.05, ocean
                  step 1, atmosphere 6 h to 5 d) in place of [1, 20] [2, 40] [3, 60] [4, 80]; objective_per_batch
                  {ocean: 1, joint: 1}, no uncoupled atmosphere batches (the matched control is the epoch-1
                  checkpoint of the joint-only twin, which has the original pairs)
  -shortlead3ep-resume, -jointshortlead3ep-resume, -sharedopt3ep-resume   the same configs continued to
                  max_epochs 3 from the one-epoch results (EXISTING_RESULTS_DS)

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

jointshort = copy.deepcopy(base)
training = jointshort["stepper_training"]
training["objective_per_batch"] = {"ocean": 1.0, "joint": 1.0}
training["joint_pairs"] = (
    [[1, 1]] * 12 + [[1, 2]] * 4 + [[1, 4]] * 2 + [[1, 12], [1, 20]]
)
del training["uncoupled_atmosphere"]
del jointshort["train_loader_uncoupled_atmosphere"]
jointshort["max_epochs"] = 1

for tag, cfg in (
    ("sharedopt1ep", shared),
    ("shortlead1ep", short),
    ("jointshortlead1ep", jointshort),
):
    (HERE / f"{BASE}-{tag}.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))

# Continuations to epoch 3 from the one-epoch results (the joint-only twin kept its storms at epoch 1 and
# lost them by epoch 3, so epoch 1 does not separate these two from a slow failure). The schedulers count
# iterations, so the continued run follows the same learning-rate path as a 3-epoch run.
for tag, cfg in (
    ("shortlead3ep", short),
    ("jointshortlead3ep", jointshort),
    ("sharedopt3ep", shared),
):
    cont = copy.deepcopy(cfg)
    cont["max_epochs"] = 3
    cont["resume_results"] = {"existing_dir": "/existing-results", "resume_wandb": True}
    (HERE / f"{BASE}-{tag}-resume.yaml").write_text(
        yaml.safe_dump(cont, sort_keys=False)
    )
print("wrote 6 configs")
