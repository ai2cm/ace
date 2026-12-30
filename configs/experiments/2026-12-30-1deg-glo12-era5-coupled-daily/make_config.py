#!/usr/bin/env python
# ruff: noqa: E501
"""1deg GLO12 + ERA5 coupled fine-tune of the 24-hour-ocean paper model, training seed 0 (Troy 2026-12-30).

Continues stage 2 of ../2026-12-09-1deg-ufs-samudrace2-pipeline (ufs1deg-era5-samudrace2-fto-then-alt-era5stats-daily-lr7e-6:
alternating atmosphere-only / ocean-only batches, lr 7e-6, 40 coupled 24-hour steps) on the GLO12 operational analysis.
Starts from the two components split out of that run's selected checkpoint (Beaker 01MASC847YDY5AM283FVAF5VGE,
training_checkpoints/ema_ckpt_0003.tar, EMA weights). What changes relative to the UFS config:
  - ocean data: the DAILY GLO12 1deg store on the UFS level grid with the cm4vars layout, stamps 18Z
    (2026-12-29-glo12-ocean-1deg-19level-1day-2022-2026-cm4vars.zarr); fractions for the atmosphere from GLO12 (the
    2026-12-08 store: 5-daily ice interpolated to 6 h, the same construction as the UFS fractions store); both on weka;
  - train 2022-06-01..2024-12-31 (945 daily states, 905 window starts to 2024-11-21), 2025 held out: validation on 2025 (ocean starts to 2025-11-21) is logged only, and the inline
    rollouts that select the checkpoint (eight 350-day runs) stay inside the training period;
  - ocean normalization: GLO12 daily training-period statistics for the ocean state; the placeholder channels and the ten
    forcing fields the atmosphere supplies keep the daily UFS values the checkpoint was trained with (dataset in launch.sh);
  - ocean loss weight 0 for hfds_total_area, tauuo, tauvo, wfo (GLO12 has none; zero-filled targets);
  - 20 epochs of about 113 batches (905 windows / 8), i.e. about as many optimizer steps as the UFS stage 2 (3 x 820);
    the 300-batch linear warm-up is kept;
  - the heat content corrector's constant: UH (W/m2) below, from the GLO12 budget
    (../2026-12-08-1deg-glo12-era5-coupled-jointpairs/glo12_constant.py on the jointpairs branch), not the UFS -2.70.

    python make_config.py
"""

import copy
import pathlib

import pandas as pd
import yaml

HERE = pathlib.Path(__file__).resolve().parent
SRC = (
    HERE.parent
    / "2026-12-09-1deg-ufs-samudrace2-pipeline"
    / "ufs1deg-era5-samudrace2-fto-then-alt-era5stats-daily-lr7e-6.yaml"
)
OCEAN = "2026-12-29-glo12-ocean-1deg-19level-1day-2022-2026-cm4vars.zarr"
FRAC = "2026-12-08-era5-1deg-6h-glo12-coupled-fractions-2022-2025.zarr"
UFS_OCEAN = "2026-12-23-ufs-replay-ocean-1deg-19level-daily-1994-2023-cm4vars.zarr"
UFS_FRAC = "2026-11-05-era5-1deg-6h-ufs-coupled-fractions-1994-2023.zarr"
TRAIN = ("2022-06-01T18:00:00", "2024-11-21T18:00:00")
VAL = ("2025-01-01T18:00:00", "2025-12-31T18:00:00")
# A subset bounds the window START times; a 40-day window runs past stop_time when the store has later data. The daily
# GLO12 store runs to 2026-12-27, so: training starts stop 40 days before 2025 (no window reaches the held-out year), and
# the validation ocean starts stop 40 days before the ERA5 store's end (first submission: 365 ocean starts against 1297
# atmosphere starts -> IndexError). The UFS configs never met this because the UFS ocean store ends inside the subset.
VAL_OCEAN = ("2025-01-01T18:00:00", "2025-11-21T18:00:00")
EPOCHS = 20
N_INLINE = 350  # coupled 24-hour steps
ZERO_WEIGHT = ["hfds_total_area", "tauuo", "tauvo", "wfo"]
# variant tag: constant_unaccounted_heating (W/m2). -2.42: GLO12 d<OHC>/dt minus the flux the atmosphere-only run
# delivers over the training period (poorly constrained: -2.4 to -5.7 with the averaging window). UFS: -2.70.
VARIANTS = {"uhm2p42": -2.42}
# 8 starts (a multiple of the 8 GPUs), 80 days apart; the last 350-day rollout ends 2024-11-29
INLINE_STARTS = [
    t.strftime("%Y-%m-%dT%H:%M:%S")
    for t in pd.date_range("2022-06-03T18:00", periods=8, freq="80D")
]
assert pd.Timestamp(INLINE_STARTS[-1]) + pd.Timedelta(days=N_INLINE) <= pd.Timestamp(
    "2024-12-31T18:00"
)
assert pd.Timestamp(TRAIN[1]) + pd.Timedelta(days=40) == pd.Timestamp(
    "2024-12-31T18:00"
)
assert pd.Timestamp(VAL_OCEAN[1]) + pd.Timedelta(days=40) == pd.Timestamp(VAL[1])


def retarget(node, subset, ocean_subset=None):
    """Point every dataset block at the GLO12 stores and set its time subset."""
    if isinstance(node, dict):
        is_ocean = False
        if node.get("file_pattern") == UFS_OCEAN:
            node["file_pattern"] = OCEAN
            is_ocean = True
        if node.get("file_pattern") == UFS_FRAC:
            node["file_pattern"] = FRAC
            node["data_path"] = "/climate-default"
        if "file_pattern" in node:
            if subset is None:
                node.pop("subset", None)
            else:
                use = ocean_subset if (is_ocean and ocean_subset) else subset
                node["subset"] = {"start_time": use[0], "stop_time": use[1]}
        for v in node.values():
            retarget(v, subset, ocean_subset)
    elif isinstance(node, list):
        for v in node:
            retarget(v, subset, ocean_subset)


def build(uh: float) -> dict:
    cfg = yaml.safe_load(SRC.read_text())
    assert cfg["max_epochs"] == 3 and cfg["optimization"]["lr"] == 7.0e-06
    assert cfg["stepper"]["ocean"]["timedelta"] == "1D" and cfg["seed"] == 0
    cfg["max_epochs"] = EPOCHS
    (inf,) = cfg["inference"]
    inf["name"] = "inference_350d"
    inf["n_coupled_steps"] = N_INLINE
    inf["loader"]["start_indices"]["times"] = INLINE_STARTS
    # no subsets in inference (not allowed); the ocean store runs past the ERA5 and fractions stores (2025-12-31T18),
    # which is harmless because every rollout ends in 2024
    retarget(inf["loader"]["dataset"], None)
    first = copy.deepcopy(cfg["train_loader"]["dataset"]["concat"][0])
    retarget(first, TRAIN)
    cfg["train_loader"]["dataset"] = first
    (val,) = cfg["validation"]
    val["name"] = "val_2025"
    retarget(val["loader"]["dataset"], VAL, VAL_OCEAN)
    assert cfg["optimization"]["scheduler"]["kwargs"]["total_iters"] == 300
    cfg["stepper_training"]["ocean"]["loss"]["weights"] = {v: 0.0 for v in ZERO_WEIGHT}
    ohc = cfg["stepper"]["ocean"]["stepper"]["step"]["config"]["corrector"]["config"][
        "ocean_heat_content_correction"
    ]
    assert ohc["constant_unaccounted_heating"] == -2.7
    ohc["constant_unaccounted_heating"] = uh
    text = yaml.safe_dump(cfg, sort_keys=False, width=120)
    assert UFS_OCEAN not in text and UFS_FRAC not in text and "/era5frac" not in text
    return cfg


for tag, uh in VARIANTS.items():
    cfg = build(uh)
    name = f"glo12-1deg-era5-24h-alt-lr7e-6-seed0-{tag}"
    header = (
        "# 1deg GLO12 + ERA5 coupled fine-tune of the 24-hour-ocean model, training seed 0 (stage 2 lr 7e-6, epoch 3 EMA;\n"
        f"# Beaker 01MASC847YDY5AM283FVAF5VGE): alternating stage continued on daily GLO12 2022-06..2024-12, 2025 held out;\n"
        f"# corrector constant {uh:g} W/m2. Generated by make_config.py.\n"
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
