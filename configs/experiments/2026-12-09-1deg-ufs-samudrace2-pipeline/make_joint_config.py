# ruff: noqa: E501
"""1deg UFS + ERA5 joint-pairs coupled fine-tune with the SamudrACE2 recipe (Troy 2026-12-09).

Template = the CM4 run SamudrACE2-ohybridsstdiag_a2p5-jointpairs-o2a2rs0 (wandb ace-samudra-coupled-cm4/p40e5561,
configs/experiments/SamudrACE2/coupled/jointpairs on exper/2026-12-01-SamudrACE2): one stage from the two uncoupled
checkpoints; each coupled batch optimizes the ocean or one joint pair [[1,20],[2,40],[3,60],[4,80]]; half of each
epoch is uncoupled atmosphere batches (objective weights 1:1:2); 2-member ensemble loss; and the closed-form helical
learning-rate schedules of ai2cm/ace#1659 (cherry-picked on this branch):
  ocean       AdamW 7e-5, warm-up over the first eighth, cosine with period a quarter of the run, linear decay to 0;
  atmosphere  AdamW 7e-7, cosine starting at its trough with period half the run, linear decay to 0.
The CM4 run has 4 epochs of 2920 batches; here 16 epochs of 330, with every schedule length at the same fraction of
the run. Data, validation, inline inference and the uncoupled ERA5 atmosphere batches are those of
../2026-11-19-1deg-ufs-era5-coupled-jointpairs/ufs1deg-era5-ace2p5cm4-jointpairs-x6.yaml (the same recipe with the
schedules approximated by linear segments).

Components: ocean = the UFS fine-tune of the SamudrACE2 CM4 ocean-only checkpoint rs2 (make_ocean_config.py), with its
stepper block; atmosphere = the ERA5 fine-tune (Beaker results 01M7RB15DWN6N4GMFN37363CBQ) of the CM4 atmosphere
cm4_randco2v2_...-atmos_ace2p5_ft_multistep-rs2 (01M776VD0FMXFD6MYN8BVDTM4R), same stepper block as the template.
The heat-content corrector constant is the atmosphere-only budget of that atmosphere over ERA5 SST for the training
years (amip_constant.py on its 1979-2025 run), passed on the command line.

    python make_joint_config.py <constant_unaccounted_heating in W/m2> [ufssst]
"""

import copy
import pathlib
import sys

import yaml

HERE = pathlib.Path(__file__).resolve().parent
TEMPLATE = (
    HERE.parent
    / "2026-11-19-1deg-ufs-era5-coupled-jointpairs/ufs1deg-era5-ace2p5cm4-jointpairs-x6.yaml"
)
OCEAN = HERE / "samudrace2-ocean-rs2-ufsft-uhm3p32.yaml"
CM4_TOTAL = 11680
NAME = "ufs1deg-era5-samudrace2-jointpairs"
uh = round(float(sys.argv[1]), 2)
assert -6.0 < uh < 0.0, uh

cfg = yaml.safe_load(TEMPLATE.read_text())
total = cfg["max_epochs"] * 330
assert cfg["max_epochs"] == 16
assert cfg["stepper_training"]["objective_per_batch"] == {
    "ocean": 1.0,
    "joint": 1.0,
    "uncoupled_atmosphere": 2.0,
}


def scaled(n: int) -> int:
    return round(n * total / CM4_TOTAL)


for component, lr, scheduler in (
    (
        "atmosphere",
        7.0e-07,
        {
            "period": scaled(5840),
            "min_factor": 0.0,
            "cosine_start": "trough",
            "decay_end": total,
            "step_each_iteration": True,
        },
    ),
    (
        "ocean",
        7.0e-05,
        {
            "period": scaled(2920),
            "min_factor": 0.001,
            "cosine_start": "peak",
            "warmup_iters": scaled(1460),
            "warmup_start_factor": 0.01,
            "decay_end": total,
            "step_each_iteration": True,
        },
    ),
):
    opt = cfg["optimization"][component]
    assert opt["optimizer_type"] == "AdamW" and opt["lr"] == lr, opt
    opt["scheduler"] = scheduler

ocean = copy.deepcopy(yaml.safe_load(OCEAN.read_text())["stepper"])
ohc = ocean["step"]["config"]["corrector"]["config"]["ocean_heat_content_correction"]
ohc["constant_unaccounted_heating"] = uh
old = cfg["stepper"]["ocean"]["stepper"]
diff = {k for k in set(old) | set(ocean) if old.get(k) != ocean.get(k)}
assert diff <= {"input_masking", "step"}, diff
cfg["stepper"]["ocean"]["stepper"] = ocean

# Variant "ufssst" (Troy 2026-12-10): the uncoupled atmosphere batches see what the coupled batches see. Their
# surface_temperature is the replay SST in ocean cells and their fractions are the coupled ones, both from the
# 2026-12-07-ufs-replay-sst-atmos-forcing store (sea_ice_fraction 0 over land; the coupled fractions store has NaN
# there). Merge takes a variable from the first source that has it. These batches are then limited to the coupled
# training periods. The constant passed in must be the atmosphere-only budget over the replay SST.
VARIANT = sys.argv[2] if len(sys.argv) > 2 else ""
assert VARIANT in ("", "ufssst"), VARIANT
if VARIANT:
    NAME = f"{NAME}-{VARIANT}"
    coupled = [
        c["atmosphere"]["merge"] for c in cfg["train_loader"]["dataset"]["concat"]
    ]
    n_sources = len(coupled[0])
    assert all(len(m) == n_sources for m in coupled)
    ufs_sst = {
        "data_path": "/climate-default",
        "file_pattern": "2026-12-07-ufs-replay-sst-atmos-forcing-1deg-6h-1994-2023.zarr",
        "engine": "zarr",
    }
    cfg["train_loader_uncoupled_atmosphere"]["dataset"] = {
        "merge": [
            {
                "concat": [
                    {**ufs_sst, "subset": copy.deepcopy(m[0]["subset"])}
                    for m in coupled
                ]
            }
        ]
        + [{"concat": [copy.deepcopy(m[i]) for m in coupled]} for i in range(n_sources)]
    }

header = (
    f"# {NAME}: 1deg UFS + ERA5 joint-pairs coupled fine-tune, SamudrACE2 recipe (wandb p40e5561) with the helical\n"
    f"# schedules of ai2cm/ace#1659; heat-content corrector constant {uh} W/m2. Generated by make_joint_config.py.\n"
    + (
        "# Uncoupled atmosphere batches over the replay SST and coupled fractions.\n"
        if VARIANT
        else ""
    )
    + f"# Launch: {'VARIANT=' + VARIANT + ' ' if VARIANT else ''}OCEAN_DS=<UFS ocean fine-tune results> ./launch-joint.sh\n"
)
for sfx in ("", "-resume"):
    out = copy.deepcopy(cfg)
    if sfx:
        out["resume_results"] = {
            "existing_dir": "/existing-results",
            "resume_wandb": True,
        }
    (HERE / f"{NAME}{sfx}.yaml").write_text(
        header + yaml.safe_dump(out, sort_keys=False, width=120)
    )
print(
    "wrote",
    NAME,
    "constant",
    uh,
    "total batches",
    total,
    {k: v["scheduler"] for k, v in cfg["optimization"].items()},
)
