"""Hindcast configs for the ERA5 land-snow atmosphere with the UFS 1deg ocean.

Three arms on the same 108 starts (the 2002-2010 monthly UFS 5-day stamps of the
ENSO hindcast protocol; both models hold those years out), 185 days each:

- coupled: the snow atmosphere and the lifted ocean of a UFS + ERA5 coupled
  fine-tune, two-checkpoint (zero-shot) form, daily atmosphere / 5-day ocean.
- ufsfrac: the snow atmosphere alone on the same store (observed ERA5 sea surface
  temperature, UFS/MOM6 surface fractions).
- native: the snow atmosphere alone on the stores it was trained on (ERA5
  fractions); its labels are the 00Z six hours after each start stamp.
- hybfrac / coupledhyb: as ufsfrac / coupled with the hybrid fraction store merged
  first (ERA5 land fraction except large lakes without MOM6 ocean); the UFS land
  fraction costs the snow model its snow in lake-rich cells.

Snow water, snow cover and 2 m temperature are written as 5-day means.
"""

import pathlib
import re

import yaml

HERE = pathlib.Path(__file__).parent
PROTOCOL = HERE.parent / "2026-11-05-1deg-ufs-era5-coupled-ft" / "eval"
YEARS = range(2002, 2011)
SEEDS = (1, 2, 3)
N_DAYS = 185
STORE = "2026-12-03-era5-1deg-daily-land-snow-ufs-coupled-1993-2011.zarr"
NATIVE = "2026-08-07-era5-1deg-8layer-daily-1940-2025"
HYBRID = "2026-12-03-era5-1deg-daily-ufs-coupled-hybrid-fractions-1993-2011.zarr"
OCEAN = "2026-10-06-ufs-replay-ocean-1deg-19level-1994-2023-cm4vars.zarr"
SAVE = ["surface_snow_amount_masked", "surface_snow_area_fraction_masked", "TMP2m"]
LOGGING = {
    "log_to_screen": True,
    "log_to_wandb": True,
    "log_to_file": True,
    "project": "ace-samudra-coupled-cm4",
    "entity": "ai2cm",
}


def starts(year: int) -> list[str]:
    name = f"coupled-evaluator-config-ufs1deg-era5-hindcast-{year}-singleckpt.yaml"
    times = yaml.safe_load((PROTOCOL / name).read_text())["loader"]["start_indices"]
    assert len(times["times"]) == 12
    return times["times"]


def plus_6h(stamp: str) -> str:
    import pandas as pd

    return (pd.Timestamp(stamp) + pd.Timedelta("6h")).strftime("%Y-%m-%dT%H:%M:%S")


def weka(pattern: str) -> dict:
    return {"data_path": "/climate-default", "file_pattern": pattern, "engine": "zarr"}


def atmosphere_store(hybrid: bool) -> dict:
    return {"merge": [weka(HYBRID), weka(STORE)]} if hybrid else weka(STORE)


def coupled(year: int, seed: int, hybrid: bool = False) -> dict:
    stress = ["eastward_surface_wind_stress", "northward_surface_wind_stress"]
    return {
        "experiment_dir": "/results",
        "checkpoint_path": {
            "ocean": {"timedelta": "5D", "path": "/ocean_ckpt.tar"},
            "atmosphere": {"timedelta": "1D", "path": "/atmos_ckpt.tar"},
            "sst_name": "sst",
            "ocean_fraction_prediction": {
                "land_fraction_name": "land_fraction",
                "sea_ice_fraction_name": "ocean_sea_ice_fraction",
                "sea_ice_fraction_name_in_atmosphere": "sea_ice_fraction",
            },
            "atmosphere_output_rename": {
                n: re.sub("_wind_stress$", "_stress", n) for n in stress
            },
            "atmosphere_output_scale": {n: -1.0 for n in stress},
        },
        "n_coupled_steps": 36,  # 180 days; must divide by the steps in memory
        "coupled_steps_in_memory": 2,
        "loader": {
            "num_data_workers": 2,
            "dataset": {"ocean": weka(OCEAN), "atmosphere": atmosphere_store(hybrid)},
            "start_indices": {"times": starts(year)},
        },
        "aggregator": {"log_zonal_mean_images": False, "log_histograms": False},
        "data_writer": {
            "ocean": {"save_prediction_files": True, "names": ["sst"]},
            "atmosphere": {
                "save_prediction_files": True,
                "save_monthly_files": False,
                "names": SAVE,
                "time_coarsen": {"coarsen_factor": 5},
            },
        },
        "logging": LOGGING,
        "seed": seed,
    }


def uncoupled(year: int, seed: int, native: bool, hybrid: bool = False) -> dict:
    if native:
        dataset: dict = {
            "merge": [weka(f"{NATIVE}.zarr"), weka(f"{NATIVE}-land-snow-masked.zarr")]
        }
        times = [plus_6h(t) for t in starts(year)]
    else:
        dataset = atmosphere_store(hybrid)
        times = starts(year)
    return {
        "experiment_dir": "/results",
        "n_forward_steps": N_DAYS,
        "forward_steps_in_memory": 10,
        "checkpoint_path": "/atmos_ckpt.tar",
        "logging": LOGGING,
        "loader": {
            "start_indices": {"times": times},
            "dataset": dataset,
            "num_data_workers": 2,
        },
        "aggregator": {"log_zonal_mean_images": False, "log_histograms": False},
        "data_writer": {
            "save_prediction_files": True,
            "save_monthly_files": False,
            "names": SAVE,
            "time_coarsen": {"coarsen_factor": 5},
        },
        "seed": seed,
    }


if __name__ == "__main__":
    out = HERE / "eval"
    out.mkdir(exist_ok=True)
    for year in YEARS:
        for seed in SEEDS:
            arms = {
                "coupled": coupled(year, seed),
                "ufsfrac": uncoupled(year, seed, native=False),
                "native": uncoupled(year, seed, native=True),
                "hybfrac": uncoupled(year, seed, native=False, hybrid=True),
                "coupledhyb": coupled(year, seed, hybrid=True),
            }
            for arm, config in arms.items():
                path = out / f"snow-hindcast-{arm}-{year}-seed{seed}.yaml"
                path.write_text(yaml.safe_dump(config, sort_keys=False))
    print(len(list(out.glob("*.yaml"))), "configs")
