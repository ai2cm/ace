# ruff: noqa: E501
# mypy: ignore-errors
"""Evaluator configs for the 1deg GLO12 + ERA5 fine-tune of the 24-hour-ocean model: the 5-day suite of
../2026-12-08-1deg-glo12-era5-coupled-jointpairs (jointpairs branch) with one-day coupled steps and the SAME start dates.

Single coupled checkpoint at /ckpt.tar (it carries the GLO12 masks and its trained corrector constant, so no override).
- fullrecord-2022-2025: one free rollout over the whole record (2022-06-03 .. 2025-12-24, 1300 steps), monthly outputs.
- hindcast-2025-6mo-ens8: held-out 2025, starts Jan-Jun x 8 noise members, 180 steps.
- hindcast-2025-jan-12mo-ens8: the January 2025 start x 8 members, 350 steps.
- hindcast-calib-2023-2024: 18 in-sample starts Jan 2023 .. Jun 2024 x 4 members, 180 steps (drift by lead).
- s2s-n<K>-hindcast-<Y>: the sub-seasonal design of the UFS paper suite (monthly starts, 50 one-day steps, daily
  atmosphere prediction + target files for the MJO and weekly land scores, seed K): n1..n8 for held-out 2025
  (Jan-Nov starts; the ERA5 stores end 2025-12-31) and n1..n8 for the in-sample years 2023 and 2024 (drift by lead).
"""

import copy
import pathlib

import pandas as pd
import yaml

HERE = pathlib.Path(__file__).parent
STAMPS = pd.date_range("2022-06-03T18:00", "2025-12-24T18:00", freq="5D")


def first_stamp(month):
    s = STAMPS[STAMPS >= pd.Timestamp(month)][0]
    return s.strftime("%Y-%m-%dT%H:%M:%S")


OCEAN_NAMES = [
    "sst",
    "thetao_0",
    "thetao_5",
    "thetao_10",
    "so_0",
    "ocean_sea_ice_fraction",
    "sea_ice_volume",
    "hfds_total_area",
    "zos",
]
ATMOS_NAMES = [
    "surface_temperature",
    "TMP2m",
    "DSWRFsfc",
    "DLWRFsfc",
    "ULWRFsfc",
    "USWRFsfc",
    "LHTFLsfc",
    "SHTFLsfc",
    "PRATEsfc",
    "eastward_surface_wind_stress",
    "northward_surface_wind_stress",
    "sea_ice_fraction",
    "ocean_fraction",
]
BASE = {
    "experiment_dir": "/results",
    "checkpoint_path": "/ckpt.tar",
    "n_coupled_steps": None,
    "coupled_steps_in_memory": None,
    "loader": {
        "num_data_workers": 2,
        "dataset": {
            "ocean": {
                "data_path": "/climate-default",
                "file_pattern": "2026-12-29-glo12-ocean-1deg-19level-1day-2022-2026-cm4vars.zarr",
                "engine": "zarr",
            },
            "atmosphere": {
                "merge": [
                    {
                        "data_path": "/climate-default",
                        "file_pattern": "2026-12-08-era5-1deg-6h-glo12-coupled-fractions-2022-2025.zarr",
                        "engine": "zarr",
                    },
                    {
                        "data_path": "/climate-default",
                        "file_pattern": "2026-03-19-era5-1deg-8layer-1940-2025.zarr",
                        "engine": "zarr",
                        "overwrite": {"multiply_scalar": {"PRMSL": 0.01}},
                    },
                    {
                        "data_path": "/climate-default",
                        "file_pattern": "2026-11-17-era5-1deg-ace2p5-extra-1940-2025.zarr",
                        "engine": "zarr",
                    },
                ]
            },
        },
        "start_indices": {"times": None},
    },
    "aggregator": {"log_zonal_mean_images": False, "log_histograms": False},
    "data_writer": {
        "ocean": {
            "save_prediction_files": False,
            "save_monthly_files": True,
            "names": OCEAN_NAMES,
        },
        "atmosphere": {
            "save_prediction_files": False,
            "save_monthly_files": True,
            "names": ATMOS_NAMES,
        },
    },
    "logging": {
        "log_to_screen": True,
        "log_to_wandb": True,
        "log_to_file": True,
        "project": "ace-samudra-coupled-cm4",
        "entity": "ai2cm",
    },
}
months25 = [f"2025-{m:02d}-01" for m in range(1, 7)]
calib = [str(p) + "-01" for p in pd.period_range("2023-01", "2024-06", freq="M")]
# One job per start (2025) or per 3 starts (calibration), as in the 5-day suite. 5 one-day coupled steps in memory with
# up to 12 samples is what the UFS 24-hour hindcast configs run with (20 atmosphere steps in memory).
SUITE = {
    "fullrecord-2022-2025": (
        1300,
        10,
        [STAMPS[0].strftime("%Y-%m-%dT%H:%M:%S")],
        "whole-record free rollout from 2022-06-03 (2025 is the holdout)",
    ),
    "hindcast-2025-jan-12mo-ens8": (
        350,
        5,
        [first_stamp("2025-01-01")] * 8,
        "held-out 2025: January start x 8 noise members, 350 one-day steps",
    ),
}
for m in months25:
    SUITE[f"hindcast-2025-6mo-ens8-m{m[5:7]}"] = (
        180,
        5,
        [first_stamp(m)] * 8,
        f"held-out 2025: the {m[:7]} start x 8 noise members, 180 one-day steps",
    )
for k in range(0, len(calib), 3):
    grp = calib[k : k + 3]
    SUITE[f"hindcast-calib-2023-2024-g{k // 3 + 1}"] = (
        180,
        5,
        [first_stamp(m) for m in grp for _ in range(4)],
        f"in-sample drift calibration: starts {grp[0][:7]}..{grp[-1][:7]} x 4 members, 180 one-day steps",
    )
S2S_ATMOS = ["ULWRFtoa", "PRESsfc", "TMP2m", "PRATEsfc"] + [
    f"eastward_wind_{k}" for k in range(8)
]
S2S = {}
for year, seeds in ((2023, range(1, 9)), (2024, range(1, 9)), (2025, range(1, 9))):
    starts = [first_stamp(f"{year}-{m:02d}-01") for m in range(1, 13)]
    starts = [
        t for t in starts if pd.Timestamp(t) + pd.Timedelta(days=50) <= STAMPS[-1]
    ]
    for k in seeds:
        S2S[f"s2s-n{k}-hindcast-{year}"] = (starts, k)
        SUITE[f"s2s-n{k}-hindcast-{year}"] = (
            50,
            5,
            starts,
            f"sub-seasonal hindcast {year}: {len(starts)} monthly starts, noise seed {k}, 50 one-day steps, daily output",
        )
for tag, (n, mem, times, what) in SUITE.items():
    last = pd.Timestamp(max(times)) + pd.Timedelta(days=n)
    assert last <= STAMPS[-1], (tag, last)
    cfg = copy.deepcopy(BASE)
    cfg["n_coupled_steps"], cfg["coupled_steps_in_memory"] = n, mem
    assert n % mem == 0
    cfg["loader"]["start_indices"]["times"] = times
    if tag in S2S:
        cfg["data_writer"] = {
            "ocean": {
                "save_prediction_files": True,
                "save_monthly_files": False,
                "names": ["sst", "zos", "ocean_sea_ice_fraction"],
            },
            "atmosphere": {
                "save_prediction_files": True,
                "save_monthly_files": False,
                "names": S2S_ATMOS,
                "time_coarsen": {"coarsen_factor": 4},
            },
        }
        cfg["seed"] = S2S[tag][1]
    name = f"coupled-evaluator-config-glo12-1deg-era5-{tag}.yaml"
    (HERE / "eval" / name).write_text(
        f"# 1deg GLO12 + ERA5 fine-tune of the 24-hour-ocean model, {what}. Generated by make_eval_configs.py.\n"
        + yaml.safe_dump(cfg, sort_keys=False, width=120)
    )
    print(name, n, "steps,", len(times), "samples, last target", last.date())
