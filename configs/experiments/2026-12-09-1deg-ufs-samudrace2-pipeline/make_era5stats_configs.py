# ruff: noqa: E501
"""Coupled stages on the ERA5-statistics atmosphere (atmosphere/make_config.py), Troy 2026-12-19.

The atmosphere was retrained with ERA5 normalization statistics and training years harmonized with the ocean, so the
heat-content corrector constant and both coupled stages are redone. Each config is an existing one with only the
constant replaced (the constant comes from the new atmosphere's own run over the replay SST, amip_constant.py):
  fto-era5stats                 ufs1deg-era5-samudrace2-fto.yaml (ocean trained, atmosphere frozen)
  fto-then-alt-era5stats        ufs1deg-era5-samudrace2-fto-then-alt.yaml (arm A, alternating)
  fto-then-alt-era5stats-seed{1,2,3}   arm A with only the seed changed
and two stage-2 arms that add one batch type to alternating (objective_per_batch written out, 1:1:1):
  fto-then-alt-era5stats-randco2   + uncoupled atmosphere batches on the CM4 random-CO2 runs (arm B; loader and
                                   schedule of ufs1deg-era5-samudrace2-jointpairs-ftjoint-randco2.yaml)
  fto-then-alt-era5stats-joint     + joint-pair batches [1, 20] [2, 40] [3, 60] [4, 80] (arm C)
  fto-then-alt-era5stats-both      + simultaneous batches: ocean and atmosphere schedules optimized together (arm D)
  fto-then-alt-era5stats-both-randco2   arm D + arm B's uncoupled random-CO2 atmosphere batches, 1:1:1:1 (arm E)
The launchers must mount the new atmosphere and its statistics (ATMOS_DS, ATMOS_STATS_DS).

    python make_era5stats_configs.py <constant_unaccounted_heating in W/m2> [output directory]
"""

import copy
import pathlib
import sys

import yaml

HERE = pathlib.Path(__file__).resolve().parent
uh = round(float(sys.argv[1]), 2)
assert -6.0 < uh < 0.0, uh
out = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else HERE
PREFIX = "ufs1deg-era5-samudrace2-"


def load(name):
    return yaml.safe_load((HERE / f"{PREFIX}{name}.yaml").read_text())


def set_constant(node):
    n = 0
    if isinstance(node, dict):
        for key, value in node.items():
            if key == "constant_unaccounted_heating":
                node[key] = uh
                n += 1
            else:
                n += set_constant(value)
    elif isinstance(node, list):
        n += sum(set_constant(value) for value in node)
    return n


def write(name, cfg):
    (out / f"{PREFIX}{name}.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))


randco2 = load("jointpairs-ftjoint-randco2")
joint = load("jointpairs-ftjoint-ufssst")
for suffix in ("", "-resume"):
    fto = load(f"fto{suffix}")
    assert set_constant(fto) == 1
    write(f"fto-era5stats{suffix}", fto)

    alt = load(f"fto-then-alt{suffix}")
    assert alt["seed"] == 0 and set_constant(alt) == 1
    write(f"fto-then-alt-era5stats{suffix}", alt)
    for seed in (1, 2, 3):
        alt_seed = copy.deepcopy(alt)
        alt_seed["seed"] = seed
        write(f"fto-then-alt-era5stats-seed{seed}{suffix}", alt_seed)

    training = alt["stepper_training"]
    assert training.pop("optimize_single_component_per_batch") is True

    arm_b = copy.deepcopy(alt)
    arm_b["stepper_training"]["objective_per_batch"] = {
        "atmosphere": 1.0,
        "ocean": 1.0,
        "uncoupled_atmosphere": 1.0,
    }
    arm_b["stepper_training"]["uncoupled_atmosphere"] = copy.deepcopy(
        randco2["stepper_training"]["uncoupled_atmosphere"]
    )
    arm_b["train_loader_uncoupled_atmosphere"] = copy.deepcopy(
        randco2["train_loader_uncoupled_atmosphere"]
    )
    write(f"fto-then-alt-era5stats-randco2{suffix}", arm_b)

    arm_c = copy.deepcopy(alt)
    arm_c["stepper_training"]["objective_per_batch"] = {
        "atmosphere": 1.0,
        "ocean": 1.0,
        "joint": 1.0,
    }
    arm_c["stepper_training"]["joint_pairs"] = copy.deepcopy(
        joint["stepper_training"]["joint_pairs"]
    )
    write(f"fto-then-alt-era5stats-joint{suffix}", arm_c)

    # arm D: + simultaneous batches (both schedules optimized in one batch)
    arm_d = copy.deepcopy(alt)
    arm_d["stepper_training"]["objective_per_batch"] = {
        "atmosphere": 1.0,
        "ocean": 1.0,
        "both": 1.0,
    }
    write(f"fto-then-alt-era5stats-both{suffix}", arm_d)

    # arm E: arm D + arm B's uncoupled random-CO2 atmosphere batches
    arm_e = copy.deepcopy(arm_b)
    arm_e["stepper_training"]["objective_per_batch"] = {
        "atmosphere": 1.0,
        "ocean": 1.0,
        "both": 1.0,
        "uncoupled_atmosphere": 1.0,
    }
    write(f"fto-then-alt-era5stats-both-randco2{suffix}", arm_e)
print("wrote 18 configs with constant", uh)
