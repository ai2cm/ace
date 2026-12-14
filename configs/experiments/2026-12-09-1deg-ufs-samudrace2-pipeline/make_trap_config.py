# ruff: noqa: E501
"""Seed-0 joint stage with the non-decaying trapezoid atmosphere learning-rate schedule (Troy / James 2026-12-14).

Every joint stage on the SamudrACE2 atmosphere loses its tropical cyclones in the early training block. Its atmosphere
schedule (warm-up then cosine to zero) may leave the atmosphere stuck: the storms partly return between epochs 3 and 12
while the rate is already decaying. This config is ufs1deg-era5-samudrace2-jointpairs-ftjoint-ufssst.yaml with only the
atmosphere optimization block replaced by the atmosphere block of the trapezoid joint-pairs recipe
(origin/exper/2026-11-16-SamudrACEv2, configs/experiments/SamudrACEv2/coupled/jptrap-omuonnull-aadamw/train-config.yaml:
1e-6 after a warm-up, three cosine pulses to 1e-5, never decaying below 1e-6), its segment lengths rescaled from that
run's 21901 batches to this run's. The ocean optimizer and schedule, the data and everything else are unchanged.

    python make_trap_config.py
"""

import copy
import pathlib

import yaml

HERE = pathlib.Path(__file__).resolve().parent
BASE = "ufs1deg-era5-samudrace2-jointpairs-ftjoint-ufssst"
NAME = f"{BASE}-atmtrap"
TOTAL = 2964  # 12 epochs of 247 batches (seed-0 run)
# segment ends as fractions of the run: warm-up, flat, pulse, flat, pulse, flat, pulse, flat
ENDS = [0.05, 0.20, 0.30, 0.50, 0.60, 0.80, 0.90, 1.00]
edges = [round(f * TOTAL) for f in ENDS]
lengths = [b - a for a, b in zip([0] + edges[:-1], edges)]


def flat(n):
    return {
        "type": "ConstantLR",
        "step_each_iteration": True,
        "kwargs": {"factor": 1.0, "total_iters": n + 1},
    }


def pulse(n):
    return {
        "type": "OneCycleLR",
        "step_each_iteration": True,
        "kwargs": {
            "max_lr": 1.0e-05,
            "total_steps": n + 1,
            "pct_start": 0.25,
            "anneal_strategy": "cos",
            "cycle_momentum": False,
            "div_factor": 10.0,
            "final_div_factor": 1.0,
        },
    }


warmup = {
    "type": "LinearLR",
    "step_each_iteration": True,
    "kwargs": {"start_factor": 0.1, "end_factor": 1.0, "total_iters": lengths[0]},
}
schedulers = [warmup] + [
    (flat if i % 2 else pulse)(n) for i, n in enumerate(lengths[1:], start=1)
]
for suffix in ("", "-resume"):
    cfg = yaml.safe_load((HERE / f"{BASE}{suffix}.yaml").read_text())
    assert cfg["max_epochs"] == 12 and cfg["seed"] == 0
    atmosphere = cfg["optimization"]["atmosphere"]
    atmosphere["lr"] = 1.0e-06
    atmosphere["scheduler"] = {
        "schedulers": copy.deepcopy(schedulers),
        "milestones": edges[:-1],
    }
    (HERE / f"{NAME}{suffix}.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    print("wrote", NAME + suffix, "segment ends", edges)
