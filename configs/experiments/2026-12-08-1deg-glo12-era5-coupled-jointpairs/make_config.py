#!/usr/bin/env python
# ruff: noqa: E501
"""1deg GLO12 + ERA5 coupled fine-tune of the UFS-trained joint model (Troy 2026-12-08): the joint stage of
../2026-11-19-1deg-ufs-era5-coupled-jointpairs (ftjoint-o3e5-a3e6: ocean / joint pair / uncoupled ERA5 atmosphere batches
1:1:1, ocean lr 3e-5, atmosphere peak lr 3e-6) continued on the GLO12 operational analysis.

Starts from the two components lifted out of the joint seed-0 coupled checkpoint (Beaker 01M8TG4SQ73SG7TC6E54Q6QA3P,
best_inference_ckpt.tar). What changes relative to the UFS config:
  - ocean data: the GLO12 1deg store on the UFS level grid with the cm4vars layout (build_glo12_cm4vars_store.py), stamps
    18Z; fractions for the atmosphere from GLO12 (build_glo12_fractions_store.py); both on weka;
  - train 2022-06-03..2024-12-29 (189 states), 2025 held out: one-step validation on 2025 is logged only, and the inline
    rollouts that select the checkpoint (four 350-day windows) stay inside the training period;
  - ocean normalization: GLO12 training-period statistics (placeholder channels keep the UFS values);
  - ocean loss weight 0 for hfds_total_area, tauuo, tauvo, wfo (GLO12 has none; zero-filled targets);
  - 30 epochs of about 35 batches (23 coupled + 12 uncoupled) with the schedules at the same fractions of the run;
  - the heat content corrector's constant: UH (W/m2) below, from the GLO12 budget (glo12_constant.py), not the UFS -2.76.

    python make_config.py
"""

import copy
import pathlib

import pandas as pd
import yaml

HERE = pathlib.Path(__file__).resolve().parent
SRC = (
    HERE.parent
    / "2026-11-19-1deg-ufs-era5-coupled-jointpairs"
    / "ufs1deg-era5-ace2p5cm4-jointpairs-ftjoint-o3e5-a3e6.yaml"
)
OCEAN = "2026-12-08-glo12-ocean-1deg-19level-5day-2022-2025-cm4vars.zarr"
FRAC = "2026-12-08-era5-1deg-6h-glo12-coupled-fractions-2022-2025.zarr"
UFS_OCEAN = "2026-10-06-ufs-replay-ocean-1deg-19level-1994-2023-cm4vars.zarr"
UFS_FRAC = "2026-11-05-era5-1deg-6h-ufs-coupled-fractions-1994-2023.zarr"
TRAIN = ("2022-06-03T18:00:00", "2024-12-29T18:00:00")
VAL = ("2025-01-03T18:00:00", "2025-12-24T18:00:00")
EPOCHS = 30
BATCHES_PER_EPOCH = (
    35  # 23 coupled (185 windows / 8) + 12 uncoupled atmosphere (share 1/3)
)
TOTAL = EPOCHS * BATCHES_PER_EPOCH
N_INLINE = 70  # coupled steps (350 days)
ZERO_WEIGHT = ["hfds_total_area", "tauuo", "tauvo", "wfo"]
# variant tag: constant_unaccounted_heating (W/m2)
# -2.42: GLO12 d<OHC>/dt minus the flux the atmosphere-only run delivers, training period (glo12_constant.json). Poorly
# constrained: GLO12 heat content is not budget-consistent (quarterly swings of 20-30 W/m2 against the flux) and the
# value runs from -2.4 to -5.7 with the averaging window. The UFS value is -2.76.
VARIANTS = {"uhm2p42": -2.42}

stamps = pd.date_range("2022-06-03T18:00", "2025-12-24T18:00", freq="5D")
assert len(stamps) == 261


def stamp_on_or_after(day: str) -> str:
    s = stamps[stamps >= pd.Timestamp(day)][0]
    assert s + pd.Timedelta(days=5 * N_INLINE) <= pd.Timestamp(TRAIN[1])
    return s.strftime("%Y-%m-%dT%H:%M:%S")


INLINE_STARTS = [
    stamp_on_or_after(d)
    # 8 starts (a multiple of the 8 GPUs), 80 days apart; the last 350-day
    # rollout ends 2024-11-29, inside the training period
    for d in pd.date_range("2022-06-03", periods=8, freq="80D").strftime("%Y-%m-%d")
]


def retarget(node, subset):
    """Point every dataset block at the GLO12 stores and set its time subset."""
    if isinstance(node, dict):
        if node.get("file_pattern") == UFS_OCEAN:
            node["file_pattern"] = OCEAN
        if node.get("file_pattern") == UFS_FRAC:
            node["file_pattern"] = FRAC
            node["data_path"] = "/climate-default"
        if "file_pattern" in node:
            if subset is None:
                node.pop("subset", None)
            else:
                node["subset"] = {"start_time": subset[0], "stop_time": subset[1]}
        for v in node.values():
            retarget(v, subset)
    elif isinstance(node, list):
        for v in node:
            retarget(v, subset)


def build(uh: float) -> dict:
    cfg = yaml.safe_load(SRC.read_text())
    cfg["max_epochs"] = EPOCHS
    # inline rollouts inside the training period
    (inf,) = cfg["inference"]
    inf["name"] = "inference_350d"
    inf["n_coupled_steps"] = N_INLINE
    inf["loader"]["start_indices"]["times"] = INLINE_STARTS
    retarget(inf["loader"]["dataset"], None)
    # training data: one period
    first = copy.deepcopy(cfg["train_loader"]["dataset"]["concat"][0])
    retarget(first, TRAIN)
    cfg["train_loader"]["dataset"] = first
    (val,) = cfg["validation"]
    val["name"] = "val_2025"
    retarget(val["loader"]["dataset"], VAL)
    opt = cfg["optimization"]
    a, o = opt["atmosphere"]["scheduler"], opt["ocean"]["scheduler"]
    a["schedulers"][0]["kwargs"]["total_iters"] = TOTAL // 4
    a["schedulers"][1]["kwargs"]["T_max"] = TOTAL - TOTAL // 4
    a["milestones"] = [TOTAL // 4]
    o["kwargs"]["total_iters"] = TOTAL // 6
    cfg["stepper_training"]["ocean"]["loss"]["weights"] = {v: 0.0 for v in ZERO_WEIGHT}
    ohc = cfg["stepper"]["ocean"]["stepper"]["step"]["config"]["corrector"]["config"][
        "ocean_heat_content_correction"
    ]
    assert ohc["constant_unaccounted_heating"] == -1.7
    ohc["constant_unaccounted_heating"] = uh
    assert cfg["checkpoint_every_n_batches"] == 100
    text = yaml.safe_dump(cfg, sort_keys=False, width=120)
    assert UFS_OCEAN not in text and UFS_FRAC not in text and "/era5frac" not in text
    return cfg


for tag, uh in VARIANTS.items():
    cfg = build(uh)
    name = f"glo12-1deg-era5-ace2p5cm4-jointpairs-ftjoint-o3e5-a3e6-{tag}"
    header = (
        "# 1deg GLO12 + ERA5 coupled fine-tune of the UFS-trained joint model (joint seed 0, Beaker 01M8TG4SQ73SG7TC6E54Q6QA3P):\n"
        f"# joint stage o3e5-a3e6 continued on GLO12 2022-06..2024-12, 2025 held out; corrector constant {uh:g} W/m2.\n"
        "# Generated by make_config.py.\n"
        f"# Launch: VARIANT={tag} ./launch.sh\n"
    )
    (HERE / f"{name}.yaml").write_text(
        header + yaml.safe_dump(cfg, sort_keys=False, width=120)
    )
    cfg["resume_results"] = {"existing_dir": "/existing-results", "resume_wandb": True}
    (HERE / f"{name}-resume.yaml").write_text(
        header + yaml.safe_dump(cfg, sort_keys=False, width=120)
    )
    print("wrote", name, "| inline starts", INLINE_STARTS)
