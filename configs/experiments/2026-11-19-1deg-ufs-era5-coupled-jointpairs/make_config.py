#!/usr/bin/env python
# ruff: noqa: E501
"""1deg UFS + ERA5 coupled fine-tune with the one-stage joint recipe of the CM4 run
1deg-hybridsstdiag-randco2ft-x4-pclr-replay-jointpairs (configs/experiments/cm4_1pct_46to125_piC_156to235/coupled_randco2ft_x4).

Data, stepper, validation and inline inference come from base-two-stage-alternating.yaml (the alternating stage of the
two-stage UFS + ERA5 recipe with the ACE2.5-CM4-ERA5-6HR atmosphere and the corrector-kept UFS ocean, -1.7 W/m2). The
training recipe is replaced by X4's:
  - one stage from the uncoupled checkpoints (UFS ocean-only fine-tune, ERA5 atmosphere fine-tune), no ocean-only stage;
  - per-component optimizers: ocean warmup -> constant -> cosine, atmosphere cosine 0 -> peak at mid-run -> 0;
  - 4 coupled steps, ocean loss on every step, 2-member ensemble loss;
  - each coupled batch optimizes the ocean or one joint pair [[1,20],[2,40],[3,60],[4,80]] (weights 1:1), so the
    atmosphere gets coupled gradient only through the joint pairs;
  - half of each epoch's batches are uncoupled atmosphere batches (weight 2).
What differs from X4: the uncoupled atmosphere batches are ERA5 (the atmosphere's own fine-tuning data, minus the
2002-2011 hindcast years and the 2022-2023 coupled validation years), not the CM4 random-CO2 runs; 16 epochs of 330
batches instead of 4 of 2920, with the schedule milestones at the same fractions of the run; no inline atmosphere-only
inference.

    python make_config.py
"""

import copy
import pathlib
from typing import Any

import yaml

HERE = pathlib.Path(__file__).resolve().parent
EPOCHS = 16
BATCHES_PER_EPOCH = 330  # 165 coupled + 165 uncoupled atmosphere (share 0.5)
TOTAL = EPOCHS * BATCHES_PER_EPOCH
LR = 7.0e-05
SCHEDULE = {
    "outcomes": [
        {"steps": 1, "probability": 0.6},
        {"steps": 2, "probability": 0.2},
        {"steps": 4, "probability": 0.1},
        {"steps": 12, "probability": 0.05},
        {"steps": 20, "probability": 0.05},
    ]
}
ENSEMBLE_LOSS: dict[str, Any] = {
    "type": "EnsembleLoss",
    "kwargs": {"crps_weight": 0.9, "energy_score_weight": 0.1},
}
ERA5 = {
    "data_path": "/climate-default",
    "file_pattern": "2026-03-19-era5-1deg-8layer-1940-2025.zarr",
    "engine": "zarr",
    "overwrite": {"multiply_scalar": {"PRMSL": 0.01}},
}
EXTRA = {
    "data_path": "/climate-default",
    "file_pattern": "2026-11-17-era5-1deg-ace2p5-extra-1940-2025.zarr",
    "engine": "zarr",
}
# the ERA5 fine-tune's training years, without 2011 (hindcast years) and 2022 on (coupled validation)
PERIODS: list[dict[str, str]] = [
    {"stop_time": "1995-12-31"},
    {"start_time": "2012-01-01", "stop_time": "2019-12-31"},
    {"start_time": "2021-01-01", "stop_time": "2021-12-31"},
]


def optimizer(lr: float, scheduler: dict[str, Any]) -> dict[str, Any]:
    return {
        "optimizer_type": "AdamW",
        "kwargs": {"fused": True, "weight_decay": 0.01},
        "enable_automatic_mixed_precision": False,
        "use_gradient_accumulation": True,
        "max_grad_norm": 1.0,
        "lr": lr,
        "scheduler": scheduler,
    }


base: dict[str, Any] = yaml.safe_load(
    (HERE / "base-two-stage-alternating.yaml").read_text()
)
cfg = copy.deepcopy(base)
cfg["max_epochs"] = EPOCHS
cfg["optimization"] = {
    "atmosphere": optimizer(
        0.0,
        {
            "type": "CosineAnnealingLR",
            "step_each_iteration": True,
            "kwargs": {"T_max": TOTAL // 2, "eta_min": LR},
        },
    ),
    "ocean": optimizer(
        LR,
        {
            "schedulers": [
                {
                    "type": "LinearLR",
                    "step_each_iteration": True,
                    "kwargs": {
                        "start_factor": 0.01,
                        "end_factor": 1.0,
                        "total_iters": TOTAL // 4,
                    },
                },
                {
                    "type": "ConstantLR",
                    "step_each_iteration": True,
                    "kwargs": {"factor": 1.0, "total_iters": 0},
                },
                {
                    "type": "CosineAnnealingLR",
                    "step_each_iteration": True,
                    "kwargs": {"T_max": TOTAL // 2, "eta_min": 0.0},
                },
            ],
            "milestones": [TOTAL // 4, TOTAL // 2],
        },
    ),
}
old = base["stepper_training"]
cfg["stepper_training"] = {
    "n_coupled_steps": 4,
    "n_ensemble": 2,
    "ocean": {
        "parameter_init": {"weights_path": "/ocean_ckpt.tar"},
        "n_steps": 4,
        "optimize_last_step_only": False,
        "loss_weight": 1.0,
        "loss": ENSEMBLE_LOSS,
    },
    "atmosphere": old["atmosphere"],
    "joint_pairs": [[1, 20], [2, 40], [3, 60], [4, 80]],
    "objective_per_batch": {"ocean": 1.0, "joint": 1.0, "uncoupled_atmosphere": 2.0},
    "uncoupled_atmosphere": {
        "loss": {**ENSEMBLE_LOSS, "weights": {"h500": 5}},
        "n_steps": SCHEDULE,
        "optimize_last_step_only": True,
    },
}
cfg["train_loader_uncoupled_atmosphere"] = {
    "batch_size": 8,
    "num_data_workers": 4,
    "prefetch_factor": 2,
    "time_buffer": 10,
    "dataset": {
        "merge": [
            {"concat": [{**ERA5, "subset": p} for p in PERIODS]},
            {"concat": [{**EXTRA, "subset": p} for p in PERIODS]},
        ]
    },
}
cfg["checkpoint_every_n_batches"] = 100


def write(name: str, header: str, config: dict[str, Any]) -> None:
    (HERE / f"{name}.yaml").write_text(
        header + yaml.safe_dump(config, sort_keys=False, width=120)
    )
    resume = copy.deepcopy(config)
    resume["resume_results"] = {
        "existing_dir": "/existing-results",
        "resume_wandb": True,
    }
    (HERE / f"{name}-resume.yaml").write_text(
        header + yaml.safe_dump(resume, sort_keys=False, width=120)
    )


header = (
    "# 1deg UFS + ERA5 coupled fine-tune, one-stage joint recipe (CM4 X4 template): per-component schedules, ocean /\n"
    "# joint-pair objectives 1:1, half of each epoch uncoupled ERA5 atmosphere batches. Generated by make_config.py.\n"
    "# Launch: ./launch.sh\n"
)
write("ufs1deg-era5-ace2p5cm4-jointpairs", header, cfg)

# Random-CO2 variant (Troy 2026-11-20): the uncoupled atmosphere batches are the CM4 random-CO2 runs, as in X4, so the
# atmosphere keeps seeing CO2 varied independently of the climate state. Fixed-SST runs show that the ERA5 fine-tune
# lost the surface-flux response to CO2 that the CM4-only atmosphere has (net heat into the surface 400 -> 550 ppm:
# +2.0 W/m2 CM4-only, 0.0 after the ERA5 fine-tune, -0.8 after the two-stage coupled fine-tune). The stores are the
# ones in X4's train_loader_uncoupled_atmosphere: the SST-blended coupled atmosphere store first, then the full
# atmosphere-land store (carbon_dioxide in ppmv, PRMSL in hPa and DSWRFtoa are in the store, CM4 normalization).
RANDCO2_START = "0153-01-01T06:00:00"
RANDCO2_RUNS = [f"random-CO2-{x}xCO2-ic_000{i}" for x in (1, 2, 4) for i in (1, 2)]


def randco2(directory: str, suffix: str) -> dict[str, Any]:
    return {
        "concat": [
            {
                "data_path": f"/climate-default/{directory}",
                "file_pattern": f"{run}{suffix}.zarr",
                "engine": "zarr",
                "subset": {"start_time": RANDCO2_START},
            }
            for run in RANDCO2_RUNS
        ]
    }


rcfg = copy.deepcopy(cfg)
rcfg["train_loader_uncoupled_atmosphere"]["dataset"] = {
    "merge": [
        randco2("2026-10-11-CM4-like-AM4-random-CO2-coupled", "-atmosphere"),
        randco2("2026-10-11-CM4-like-AM4-random-CO2", ""),
    ]
}
rheader = (
    "# 1deg UFS + ERA5 coupled fine-tune, one-stage joint recipe (CM4 X4 template) with the uncoupled atmosphere batches\n"
    "# drawn from the CM4 random-CO2 runs instead of ERA5. Generated by make_config.py.\n"
    "# Launch: VARIANT=randco2 ./launch.sh\n"
)
write("ufs1deg-era5-ace2p5cm4-jointpairs-randco2", rheader, rcfg)
# X6 variants (Troy 2026-11-21): X4 with the CM4 X6 run's learning-rate schedules and nothing else changed. Both
# components follow repeated rise-and-fall cycles under a decaying envelope (ocean 3 cycles then a tail, atmosphere
# 2), as chains of linear segments. The atmosphere's base rate is 7e-7 (X4 peaks at 7e-5), so it moves far less.
# The segment boundaries are X6's, rescaled from its 11680 batches to this run's length.
X6 = yaml.safe_load((HERE / "x6-schedules-cm4.yaml").read_text())


def x6_optimization(component: str) -> dict[str, Any]:
    source = X6[component]["scheduler"]
    scale = TOTAL / X6["total_batches"]
    milestones: list[int] = []
    for m in source["milestones"]:
        milestones.append(
            max(round(m * scale), (milestones[-1] if milestones else 0) + 1)
        )
    edges = [0] + milestones
    schedulers = copy.deepcopy(source["schedulers"])
    for i, sched in enumerate(schedulers):
        if i < len(milestones):
            sched["kwargs"]["total_iters"] = edges[i + 1] - edges[i]
        else:
            sched["kwargs"]["total_iters"] = max(TOTAL - 1 - edges[-1], 1)
    out = copy.deepcopy(cfg["optimization"][component])
    out["lr"] = X6[component]["lr"]
    out["scheduler"] = {"schedulers": schedulers, "milestones": milestones}
    return out


for base, base_name, launch in (
    (cfg, "ufs1deg-era5-ace2p5cm4-jointpairs-x6", "VARIANT=x6"),
    (rcfg, "ufs1deg-era5-ace2p5cm4-jointpairs-x6-randco2", "VARIANT=x6-randco2"),
):
    xcfg = copy.deepcopy(base)
    xcfg["optimization"] = {k: x6_optimization(k) for k in ("atmosphere", "ocean")}
    xheader = (
        "# 1deg UFS + ERA5 coupled fine-tune, one-stage joint recipe with the CM4 X6 learning-rate schedules (X4 otherwise).\n"
        "# Generated by make_config.py.\n"
        f"# Launch: {launch} ./launch.sh\n"
    )
    write(base_name, xheader, xcfg)
# CM4 X6 initialization (Troy 2026-11-21): the X6 protocol on UFS + ERA5 starting from both components of the CM4 X6
# coupled fine-tune (its EMA epoch 3, the best inline epoch) instead of the ERA5-fine-tuned atmosphere and the UFS
# ocean-only fine-tune. Its atmosphere is the CM4 network without grouped filters or the reduced spectral ratio.
icfg = copy.deepcopy(
    yaml.safe_load(
        (HERE / "ufs1deg-era5-ace2p5cm4-jointpairs-x6-randco2.yaml").read_text()
    )
)
builder = icfg["stepper"]["atmosphere"]["stepper"]["step"]["config"]["builder"][
    "config"
]
for key in ("filter_num_groups", "spectral_ratio"):
    del builder[key]
iheader = (
    "# 1deg UFS + ERA5 coupled fine-tune, X6 protocol with random-CO2 uncoupled batches, both components initialized\n"
    "# from the CM4 X6 coupled fine-tune. Generated by make_config.py.\n"
    "# Launch: VARIANT=x6-randco2-cm4x6init ATMOS_DS=<lifted atmosphere> ATMOS_CKPT=atmos_ckpt.tar "
    "OCEAN_DS=<lifted ocean> OCEAN_CKPT=ocean_ckpt.tar ./launch.sh\n"
)
write("ufs1deg-era5-ace2p5cm4-jointpairs-x6-randco2-cm4x6init", iheader, icfg)
# FTO then joint fine-tuning (Troy 2026-12-02): the second stage of the CM4 two-stage joint recipe
# (configs/experiments/SamudrACEv2/coupled/fto-ftjoint-omuonnull-aadamw, wandb ace-samudra-coupled-cm4/qmtvkqeq) on
# UFS + ERA5, as a learning-rate sweep. The ocean starts from an FTO stage (the ocean lifted out of the ensemble-loss
# FTO of the two-stage recipe, mounted at /ocean_ckpt.tar; the atmosphere is unchanged by FTO). Each coupled batch
# optimizes the ocean or one joint pair, a third of each epoch is uncoupled ERA5 atmosphere batches (1:1:1, as the
# CM4 run). Schedules as the CM4 run: ocean linear warm-up over the first sixth then constant; atmosphere linear
# warm-up over the first quarter then cosine to zero. 12 epochs, as the alternating stage it is compared with.
# The CM4 run's rates are 3e-5 (ocean, the AdamW part of its Muon optimizer) and 3e-6 (atmosphere).
FT_EPOCHS = 12
FT_BATCHES_PER_EPOCH = 248  # 165 coupled + 83 uncoupled atmosphere (share 1/3)
FT_TOTAL = FT_EPOCHS * FT_BATCHES_PER_EPOCH
FTJOINT_LRS = {  # tag: (ocean lr, atmosphere peak lr)
    "o1e5-a1e6": (1.0e-05, 1.0e-06),
    "o3e5-a3e6": (3.0e-05, 3.0e-06),
    "o7e5-a1e5": (7.0e-05, 1.0e-05),
    "o3e5-a7e7": (3.0e-05, 7.0e-07),
}
for tag, (ocean_lr, atmos_lr) in FTJOINT_LRS.items():
    fcfg = copy.deepcopy(cfg)
    fcfg["max_epochs"] = FT_EPOCHS
    fcfg["stepper_training"]["objective_per_batch"] = {
        "ocean": 1.0,
        "joint": 1.0,
        "uncoupled_atmosphere": 1.0,
    }
    fcfg["optimization"] = {
        "atmosphere": optimizer(
            atmos_lr,
            {
                "schedulers": [
                    {
                        "type": "LinearLR",
                        "step_each_iteration": True,
                        "kwargs": {
                            "start_factor": 0.001,
                            "end_factor": 1.0,
                            "total_iters": FT_TOTAL // 4,
                        },
                    },
                    {
                        "type": "CosineAnnealingLR",
                        "step_each_iteration": True,
                        "kwargs": {"T_max": FT_TOTAL - FT_TOTAL // 4, "eta_min": 0.0},
                    },
                ],
                "milestones": [FT_TOTAL // 4],
            },
        ),
        "ocean": optimizer(
            ocean_lr,
            {
                "type": "LinearLR",
                "step_each_iteration": True,
                "kwargs": {
                    "start_factor": 0.01,
                    "end_factor": 1.0,
                    "total_iters": FT_TOTAL // 6,
                },
            },
        ),
    }
    fheader = (
        "# 1deg UFS + ERA5 coupled fine-tune, FTO then joint fine-tuning (stage 2 of the CM4 two-stage joint recipe):\n"
        f"# ocean lr {ocean_lr:g}, atmosphere peak lr {atmos_lr:g}; ocean / joint pair / uncoupled ERA5 batches 1:1:1, 12 epochs.\n"
        "# Generated by make_config.py.\n"
        f"# Launch: VARIANT=ftjoint-{tag} OCEAN_DS=<lifted FTO ocean> ./launch.sh\n"
    )
    write(f"ufs1deg-era5-ace2p5cm4-jointpairs-ftjoint-{tag}", fheader, fcfg)
    if tag == "o3e5-a3e6":
        # Atmosphere-only-budget constant (Troy 2026-12-06): the corrector constant that closes the replay's heat
        # content change against the flux ACE2.5-CM4-ERA5-6HR delivers over the observed ocean (AMIP run wandb
        # vspg07v0, training years): -2.76 W/m2. Starts from the FTO stage trained with the same constant.
        ucfg = copy.deepcopy(fcfg)
        uohc = ucfg["stepper"]["ocean"]["stepper"]["step"]["config"]["corrector"][
            "config"
        ]["ocean_heat_content_correction"]
        assert uohc["constant_unaccounted_heating"] == -1.7
        uohc["constant_unaccounted_heating"] = -2.76
        uheader = fheader.replace(
            f"# Launch: VARIANT=ftjoint-{tag} OCEAN_DS=<lifted FTO ocean> ./launch.sh",
            "# Corrector constant -2.76 W/m2 (atmosphere-only budget).\n"
            f"# Launch: VARIANT=ftjoint-{tag}-uhm2p76 OTAG=ohc-uhm2p76 OCEAN_DS=<lifted FTO ocean> ./launch.sh",
        )
        write(f"ufs1deg-era5-ace2p5cm4-jointpairs-ftjoint-{tag}-uhm2p76", uheader, ucfg)
        # UFS SST in the uncoupled atmosphere batches (Troy 2026-12-08). The ERA5 uncoupled batches put the atmosphere
        # over the ERA5 SST and ERA5 surface fractions, while the coupled batches put it over the replay ocean, whose
        # SST is 0.16 K warmer. Here the uncoupled batches see what the coupled ones see: surface_temperature is the
        # replay SST in ocean cells (2026-12-07-ufs-replay-sst-atmos-forcing store, ERA5 elsewhere) and the fractions are
        # the coupled ones. That store goes first because its sea_ice_fraction is the coupled one with 0 over land; the
        # coupled fractions store has NaN there, which an uncoupled batch cannot take (first launch died on it). Merge takes a variable from the first source that has it. The replay SST limits these batches
        # to the coupled training periods (1994-2001, 2012-2021) instead of ERA5 from 1940. Otherwise the -2.76 config.
        tcfg = copy.deepcopy(ucfg)
        coupled = [
            c["atmosphere"]["merge"] for c in tcfg["train_loader"]["dataset"]["concat"]
        ]
        n_sources = len(coupled[0])
        assert all(len(m) == n_sources for m in coupled)
        ufs_sst = {
            "data_path": "/climate-default",
            "file_pattern": "2026-12-07-ufs-replay-sst-atmos-forcing-1deg-6h-1994-2023.zarr",
            "engine": "zarr",
        }
        tcfg["train_loader_uncoupled_atmosphere"]["dataset"] = {
            "merge": [
                {
                    "concat": [
                        {**ufs_sst, "subset": copy.deepcopy(m[0]["subset"])}
                        for m in coupled
                    ]
                }
            ]
            + [
                {"concat": [copy.deepcopy(m[i]) for m in coupled]}
                for i in range(n_sources)
            ]
        }
        theader = uheader.replace(
            "uncoupled ERA5 batches", "uncoupled batches over the replay SST"
        ).replace(
            f"VARIANT=ftjoint-{tag}-uhm2p76", f"VARIANT=ftjoint-{tag}-uhm2p76-ufssst"
        )
        write(
            f"ufs1deg-era5-ace2p5cm4-jointpairs-ftjoint-{tag}-uhm2p76-ufssst",
            theader,
            tcfg,
        )
        # Training-seed twins (Troy 2026-12-06): seeds 1-3 of the best arm, each from its own seeded chain's FTO ocean
        # (ocean fine-tune and FTO of 2026-11-05-1deg-ufs-era5-coupled-ft/make_configs_seeds.py); the sweep arm is seed 0.
        for k in (1, 2, 3):
            scfg = copy.deepcopy(fcfg)
            assert scfg["seed"] == 0
            scfg["seed"] = k
            sheader = fheader.replace(
                f"# Launch: VARIANT=ftjoint-{tag} OCEAN_DS=<lifted FTO ocean> ./launch.sh",
                f"# Training seed {k}.\n"
                f"# Launch: VARIANT=ftjoint-{tag}-seed{k} OCEAN_DS=<lifted seed-{k} FTO ocean> ./launch.sh",
            )
            write(
                f"ufs1deg-era5-ace2p5cm4-jointpairs-ftjoint-{tag}-seed{k}",
                sheader,
                scfg,
            )
        # ERA5-flux ocean (Troy 2026-12-04): the sweep's best arm for the ocean fine-tuned on ERA5 fluxes. The only
        # config difference is that ocean's corrector constant (-5.88 W/m2, as in its ocean-only and FTO stages).
        ecfg = copy.deepcopy(fcfg)
        ohc = ecfg["stepper"]["ocean"]["stepper"]["step"]["config"]["corrector"][
            "config"
        ]["ocean_heat_content_correction"]
        assert ohc["constant_unaccounted_heating"] == -1.7
        ohc["constant_unaccounted_heating"] = -5.88
        eheader = fheader.replace(
            f"# Launch: VARIANT=ftjoint-{tag} OCEAN_DS=<lifted FTO ocean> ./launch.sh",
            "# ERA5-flux ocean: corrector constant -5.88 W/m2.\n"
            f"# Launch: VARIANT=ftjoint-{tag}-era5flux OTAG=ohc-era5flux OCEAN_DS=<lifted FTO ocean> ./launch.sh",
        )
        write(
            f"ufs1deg-era5-ace2p5cm4-jointpairs-ftjoint-{tag}-era5flux", eheader, ecfg
        )
print("wrote configs")
