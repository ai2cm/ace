"""Shared constants and run discovery for the post-training inference jobs.

The inference families (generate_inference_configs.py, submit_inference_jobs.py)
evaluate a checkpoint of each finished 2026-10-19 training run, and of each
finished 2026-11-09 v2 run (--arch sfno-v2, swin-v2.2-v2). A run is one config in
run_configs/ (run_configs/ft/, ft-e32/ and ft-e128/ for the ft archs,
RUN_CONFIG_SUBDIRS); its job
name (and wandb name) comes from submit_fm_jobs.config_to_job_name. Which runs
have finished, and which Beaker result dataset holds their checkpoints, is
read from Beaker (_beaker_listing), not from wandb. The November 18 sfno-v3
runs, the C96 AMIP-only runs and their ERA5-1979 counterparts store their
checkpoints on Weka and record the paths in fm_v3_jobs.json and
fm_c96amip_jobs.json (both of the latter), respectively. So do the
2026-11-25 v3 grid runs (V3_GRID_ARCHS, V3_SINGLE_SOURCE_ARCHS), recorded in
fm_v3_grid_jobs.json, except the three cells of the grid that are sfno-v3 runs
(fm_v3_jobs.json).

The 1deg, 6-hourly SFNO v2 runs (--arch sfno-v2-1deg, ONE_DEG_ARCH; wandb group
ace2-fm-1deg-2026-11-13, create_fm_1deg_jobs.py: 2 data arms x 3 seeds) keep
their checkpoints in their Beaker result datasets, like the 4deg runs. They
have 1deg configs for the eval and sst families only (ARCH_FAMILIES,
ARCH_RESOLUTIONS); their jobs run on ai2/jupiter and ai2/titan only
(ARCH_CLUSTERS, see submit_fm_1deg_jobs.py).
"""

import pathlib

import yaml
from _beaker_listing import OK, NamedExperiment, fetch_experiments_by_name
from create_fm_1deg_jobs import ARCH as ONE_DEG_TRAIN_ARCH
from create_fm_1deg_jobs import ARMS as ONE_DEG_ARMS
from create_fm_1deg_jobs import SEEDS as ONE_DEG_SEEDS
from create_fm_1deg_jobs import parent_path as one_deg_parent_path
from create_fm_1deg_jobs import run_config_name as one_deg_run_config_name
from create_fm_c96amip_jobs import ARCHS as C96AMIP_TRAIN_ARCHS
from create_fm_c96amip_jobs import ARM as C96AMIP_ARM
from create_fm_c96amip_jobs import ERA5_ARM as ERA5_1979_ARM
from create_fm_c96amip_jobs import MAX_EPOCHS as C96AMIP_MAX_EPOCHS
from create_fm_c96amip_jobs import runs as c96amip_runs
from create_fm_v3_jobs import MAX_EPOCHS as V3_MAX_EPOCHS
from create_fm_v3_jobs import runs as v3_runs
from submit_fm_1deg_jobs import BEAKER_CLUSTERS as ONE_DEG_CLUSTERS
from submit_fm_1deg_jobs import WANDB_GROUP as ONE_DEG_WANDB_GROUP
from submit_fm_jobs import (
    CONFIG_PREFIX,
    RUN_CONFIGS_DIR,
    WANDB_PREFIX,
    config_to_job_name,
)

HERE = pathlib.Path(__file__).parent
EXP_DIR = HERE.parent  # experiment root (configs, records); scripts live in scripts/
INFERENCE_CONFIGS_DIR = EXP_DIR / "inference_configs"
BEAKER_MAP_PATH = EXP_DIR / "records" / "wandb_to_beaker_map.json"
V3_ARCH = "sfno-v3"
# Weka checkpoint records of the v3 runs (submit_fm_v3_jobs.py): the 18
# sfno-v3 runs, and the 2026-11-25 grid runs.
V3_RECORD_PATH = EXP_DIR / "records" / "fm_v3_jobs.json"
V3_GRID_RECORD_PATH = EXP_DIR / "records" / "fm_v3_grid_jobs.json"


def _arm_archs(arm: str) -> dict[str, str]:
    """Inference arch -> run-config token of the create_fm_c96amip_jobs.py
    runs of `arm`, e.g. sfno-v2-c96amip -> nc-sfno-v2 for fm-c96amip.
    """
    return {
        f"{arch.removeprefix('nc-')}-{arm.removeprefix('fm-')}": arch
        for arch in C96AMIP_TRAIN_ARCHS
    }


# The 2026-11-18 single-source runs (create_fm_c96amip_jobs.py), two separate
# cohorts of SFNO v2 and Swin v2.2 v2 models: C96 AMIP-only (fm-c96amip,
# label c96) and ERA5 over the same years (fm-era5-1979, label era5).
C96AMIP_ARCHS = _arm_archs(C96AMIP_ARM)
ERA5_1979_ARCHS = _arm_archs(ERA5_1979_ARM)

# The 2026-11-25 v3 grid runs (wandb group ace2-fm-v3-grid-2026-11-25), SFNO v3
# and Swin v2.2 v3 (inference arch base -> run-config token), in two cohorts,
# 3 seeds per cell:
# - 5-source (V3_GRID_ARCHS, sfno-v3-grid and swin-v2.2-v3-grid): arms
#   fm-e3sm-balanced and fm-e3sm-temperature, c2-cellloss, masking on and
#   off. The sfno fm-e3sm-balanced maskoff cells are three of the 18 sfno-v3
#   runs (fm_v3_jobs.json), counted in both archs so the grid is complete.
# - single-source (V3_SINGLE_SOURCE_ARCHS, e.g. sfno-v3-c96amip): arms
#   fm-c96amip and fm-era5-1979 (as create_fm_c96amip_jobs.py), c1-cellloss,
#   masking off.
# The runs are listed explicitly (EXPLICIT_RUNS), not globbed: the sfno ones
# share V3_ARCH's nc-sfno-v3-fm- token, and their configs may not exist yet.
V3_GRID_TRAIN_ARCHS = {"sfno-v3": "nc-sfno-v3", "swin-v2.2-v3": "nc-swin-v2.2-v3"}
V3_GRID_ARMS = ("fm-e3sm-balanced", "fm-e3sm-temperature")
V3_GRID_MASKS = ("maskon", "maskoff")
V3_GRID_VARIANT = "c2-cellloss"
V3_SINGLE_SOURCE_VARIANT = "c1-cellloss"
V3_GRID_SEEDS = (0, 1, 2)
V3_GRID_DATE = "2026-11-25"


def v3_grid_run_names(
    token: str,
    arms: tuple[str, ...] = V3_GRID_ARMS,
    masks: tuple[str, ...] = V3_GRID_MASKS,
    variant: str = V3_GRID_VARIANT,
) -> list[str]:
    """Job names of the v3 grid runs of run-config token `token` (e.g.
    nc-swin-v2.2-v3) in `arms` x `masks`, all seeds, e.g.
    ace2-fm-nc-swin-v2.2-v3-fm-e3sm-balanced-c2-cellloss-s0-maskon.
    """
    return [
        f"{WANDB_PREFIX}{token}-{arm}-{variant}-s{seed}-{mask}"
        for arm in arms
        for mask in masks
        for seed in V3_GRID_SEEDS
    ]


V3_GRID_ARCHS = {f"{base}-grid": token for base, token in V3_GRID_TRAIN_ARCHS.items()}

# The 1deg, 6-hourly SFNO v2 runs (create_fm_1deg_jobs.py), job names e.g.
# ace2-fm-1deg-nc-sfno-v2-fm-era5-s0 (config_to_job_name keeps the 1deg tag).
ONE_DEG_ARCH = "sfno-v2-1deg"
ONE_DEG_TOKEN = f"1deg-{ONE_DEG_TRAIN_ARCH}"
ONE_DEG_RUNS = [
    config_to_job_name(one_deg_run_config_name(arm, seed))
    for arm in ONE_DEG_ARMS
    for seed in ONE_DEG_SEEDS
]


def _one_deg_max_epochs() -> int:
    (epochs,) = {
        yaml.safe_load(one_deg_parent_path(arm).read_text())["max_epochs"]
        for arm in ONE_DEG_ARMS
    }
    return epochs


# Arch -> the families it has configs for (default: every family), and the
# resolution tag of its configs (default 4deg; generate_inference_configs
# .arch_config). A family not listed is an error for that arch, never a
# silent fallback to the 4deg configs.
ARCH_FAMILIES = {ONE_DEG_ARCH: ("eval", "sst")}
ARCH_RESOLUTIONS = {ONE_DEG_ARCH: "1deg"}
DEFAULT_RESOLUTION = "4deg"
# Arch -> default Beaker clusters of its inference jobs, where they differ from
# the training submitter's: the compiled 1deg model fails on saturn's A100s.
ARCH_CLUSTERS = {ONE_DEG_ARCH: list(ONE_DEG_CLUSTERS)}
# Arch -> (run-config token, arm).
V3_SINGLE_SOURCE_ARCHS = {
    f"{base}-{arm.removeprefix('fm-')}": (token, arm)
    for arm in (C96AMIP_ARM, ERA5_1979_ARM)
    for base, token in V3_GRID_TRAIN_ARCHS.items()
}
# Archs whose runs are listed here rather than globbed from run_configs/
# (inference_run_names): sfno-v3 (its 18 runs only, not the grid runs that
# share its token) and the grid archs.
EXPLICIT_RUNS: dict[str, list[str]] = {
    V3_ARCH: [run.job_name for run in v3_runs()],
    **{arch: v3_grid_run_names(token) for arch, token in V3_GRID_ARCHS.items()},
    **{
        arch: v3_grid_run_names(token, (arm,), ("maskoff",), V3_SINGLE_SOURCE_VARIANT)
        for arch, (token, arm) in V3_SINGLE_SOURCE_ARCHS.items()
    },
    ONE_DEG_ARCH: ONE_DEG_RUNS,
}
# Archs all of whose runs train on the CM4_XSHIELD_LABELS datasets (so get
# in-sample cm4xshield / cm4-1pct jobs) without reading their configs: the
# sfno-v3 runs (whose C3 runs relabel those datasets) and the 5-source grid
# runs (whose configs may not exist yet when the tables run).
CM4_XSHIELD_ARCHS = (V3_ARCH, *V3_GRID_ARCHS)

# Arch -> arm of the single-source cohorts, for what they share: 120 epochs,
# checkpoints recorded on Weka (fm_c96amip_jobs.json; the v3 ones in
# fm_v3_grid_jobs.json), a single training label given to every inference
# dataset, and the CM4/X-SHiELD suites run out of sample.
SINGLE_SOURCE_ARCH_ARMS = {
    **dict.fromkeys(C96AMIP_ARCHS, C96AMIP_ARM),
    **dict.fromkeys(ERA5_1979_ARCHS, ERA5_1979_ARM),
    **{arch: arm for arch, (_, arm) in V3_SINGLE_SOURCE_ARCHS.items()},
}

WANDB_ENTITY = "ai2cm"
WANDB_PROJECT = "FM"

# Mounted at /ckpt.tar by the run scripts.
CHECKPOINT_PATH = "training_checkpoints/best_inference_ckpt.tar"
MOUNTED_CHECKPOINT_PATH = "/ckpt.tar"

# Checkpoint choices of submit_inference_jobs.py --ckpt: (file in the training
# result dataset, job-name suffix). Both hold EMA weights as their stepper
# weights: with validate_using_ema the trainer saves best_inference_ckpt.tar and
# every ema_ckpt_XXXX.tar inside its EMA context (ckpt.tar instead holds the raw
# weights, with the EMA weights in a side entry). ema_ckpt_0150.tar is the EMA
# checkpoint of the last epoch (max_epochs 150, ema_checkpoint_save_epochs
# start 5 step 5); checkpoint_path swaps in the arch's last epoch
# (LAST_EMA_EPOCHS) for archs with a different schedule.
CHECKPOINTS = {
    "bestinf": (CHECKPOINT_PATH, "-bestinf"),
    "lastema": ("training_checkpoints/ema_ckpt_0150.tar", "-lastema"),
}
# Last EMA checkpoint epoch of archs whose runs do not train for 150 epochs:
# the v2 runs (sfno-v2, swin-v2.2-v2; create_fm_v2_jobs.py) train 50 epochs
# with an EMA checkpoint every epoch, so their last one is ema_ckpt_0050.tar.
LAST_EMA_EPOCHS = {
    "sfno-v2": 50,
    "swin-v2.2-v2": 50,
    V3_ARCH: V3_MAX_EPOCHS,
    **dict.fromkeys(SINGLE_SOURCE_ARCH_ARMS, C96AMIP_MAX_EPOCHS),
    **dict.fromkeys([*V3_GRID_ARCHS, *V3_SINGLE_SOURCE_ARCHS], V3_MAX_EPOCHS),
    # 120 epochs, an EMA checkpoint every epoch: ema_ckpt_0120.tar.
    ONE_DEG_ARCH: _one_deg_max_epochs(),
}
# Per-epoch EMA checkpoints, further --ckpt choices of the archs in
# EPOCH_CHECKPOINT_ARCHS (the ft archs, _add_ft_archs) for the families in
# EPOCH_CHECKPOINT_FAMILIES only: name -> (file, job-name suffix), e.g.
# "ema3": ("training_checkpoints/ema_ckpt_0003.tar", "-ema3"). A name stands
# for the same file on every arch; EPOCH_CHECKPOINT_ARCHS holds the names each
# arch has jobs at (sfno-v2-ft: ema1..ema7, sfno-v2-ft-e32: ema2, ema4, ema8,
# ema16, sfno-v2-ft-e128: ema8, ema16, ema32, ema64). The arch's last epoch is
# not among them: it is lastema.
EPOCH_CHECKPOINTS: dict[str, tuple[str, str]] = {}
EPOCH_CHECKPOINT_ARCHS: dict[str, tuple[str, ...]] = {}
EPOCH_CHECKPOINT_FAMILIES = ("eval",)

# The architectures of the inference families (submit_inference_jobs.py
# --arch): arch -> run-config token. The token must be followed by "-fm-" in
# the config name, so nc-sfno never selects an nc-sfno-v2 config. The runs of
# sfno and swin-v2.2 are their four-source training cells, balanced and
# unbalanced; the e3sm cells, the res variants (variants/, not globbed) and
# one-off diagnostics are left out. The runs of sfno-v2 and swin-v2.2-v2
# (wandb group ace2-fm-2026-11-09, create_fm_v2_jobs.py) are all four of their
# data arms (fm-era5, fm-balanced, fm-e3sm-balanced, fm-spencer-balanced) x 3
# seeds; "-fm-" also keeps nc-swin-v2.2 from selecting nc-swin-v2.2-v2.
ARCHS = {
    "sfno": "nc-sfno",
    "swin-v2.2": "nc-swin-v2.2",
    "sfno-v2": "nc-sfno-v2",
    "swin-v2.2-v2": "nc-swin-v2.2-v2",
    V3_ARCH: "nc-sfno-v3",
    **C96AMIP_ARCHS,
    **ERA5_1979_ARCHS,
    **V3_GRID_ARCHS,
    **{arch: token for arch, (token, _) in V3_SINGLE_SOURCE_ARCHS.items()},
    ONE_DEG_ARCH: ONE_DEG_TOKEN,
}
DEFAULT_ARCH = "sfno"
# Subdirectory of run_configs/ holding the run configs of an arch whose
# configs are not in run_configs/ itself (the ft archs, _add_ft_archs).
RUN_CONFIG_SUBDIRS: dict[str, str] = {}
EXCLUDED_TOKENS = ("-e3sm", "-diag", "-smoke")
# Archs whose excluded tokens differ from EXCLUDED_TOKENS.
EXCLUDED_TOKENS_BY_ARCH = {
    "sfno-v2": ("-diag", "-smoke", "-fm-c96amip-", "-fm-era5-1979-"),
    "swin-v2.2-v2": ("-diag", "-smoke", "-fm-c96amip-", "-fm-era5-1979-"),
    V3_ARCH: ("-diag", "-smoke"),
}
# Date of the training wandb group of each arch whose runs are not the
# 2026-10-19 ones; it replaces "2026-10-19" in the inference wandb group names
# (submit_inference_jobs.wandb_groups). For the follow-up archs below it also
# carries the phase tag, e.g. ace2-fm-eval-ext80-2026-11-11.
GROUP_DATES = {
    "sfno-v2": "2026-11-09",
    "swin-v2.2-v2": "2026-11-09",
    V3_ARCH: "2026-11-18",
    **dict.fromkeys(C96AMIP_ARCHS, "c96amip-2026-11-18"),
    **dict.fromkeys(ERA5_1979_ARCHS, "era5-1979-2026-11-18"),
    **dict.fromkeys(V3_GRID_ARCHS, f"v3-grid-{V3_GRID_DATE}"),
    **{
        arch: f"v3-{arm.removeprefix('fm-')}-{V3_GRID_DATE}"
        for arch, (_, arm) in V3_SINGLE_SOURCE_ARCHS.items()
    },
    # ace2-fm-1deg-2026-11-13 -> 1deg-2026-11-13
    ONE_DEG_ARCH: ONE_DEG_WANDB_GROUP.removeprefix(WANDB_PREFIX),
}
DEFAULT_GROUP_DATE = "2026-10-19"
# Config variant of the CM4/X-SHiELD suites (cm4xshield, cm4-1pct) per arch
# (generate_inference_configs.CM4_XSHIELD_VARIANTS). The v2 runs train with
# HGTsfc spherical-harmonic roundtripped on every cm4/xshield dataset, so
# their suites read those datasets the same way. The swin-v2.2-v2 runs share
# the sfno-v2 runs' data config (check_shared_sources), so they share the suite.
# The v3 grid runs derive from the v2 data config too (sfno-v3 and the
# single-source archs pick theirs in generate_inference_configs).
CM4_XSHIELD_VARIANT = {
    "sfno-v2": "v2",
    "swin-v2.2-v2": "v2",
    **dict.fromkeys(V3_GRID_ARCHS, "v2"),
}


def _add_followup_archs() -> None:
    """The 2026-11-11 follow-ups of the v2 runs (create_fm_v2_followup_jobs.py)
    as archs of their own, with the v2 archs' 174 jobs per checkpoint:
    sfno-v2-ext80 and swin-v2.2-v2-ext80 (phase B, forks trained 80 more
    epochs, last EMA checkpoint ema_ckpt_0080.tar, groups tagged
    ext80-2026-11-11) and, for each chosen X in E120_RUNS,
    swin-v2.2-v2-lr{X}-e120 (phase C, 120 epochs, ema_ckpt_0120.tar, groups
    tagged lr{X}-e120-<date>). Their tokens are followed by "-fm-" too, so
    nc-swin-v2.2-v2-fm- never selects them and theirs never select a v2 run.
    Phase A (the LR sweep) gets no inference jobs.
    """
    from create_fm_v2_followup_jobs import E120_RUNS, e120_runs, ext80_runs

    runs = ext80_runs() + [run for lr in E120_RUNS for run in e120_runs(lr)]
    for run in runs:
        base = "sfno-v2" if run.arch == "nc-sfno-v2" else "swin-v2.2-v2"
        arch = f"{base}-{run.variant}"
        if arch in ARCHS:
            continue
        ARCHS[arch] = run.tag
        EXCLUDED_TOKENS_BY_ARCH[arch] = EXCLUDED_TOKENS_BY_ARCH[base]
        LAST_EMA_EPOCHS[arch] = run.max_epochs
        # The group's tag and date: ace2-fm-swin-ext80-2026-11-11 ->
        # ext80-2026-11-11.
        GROUP_DATES[arch] = run.group.split("-", 3)[3]
        CM4_XSHIELD_VARIANT[arch] = CM4_XSHIELD_VARIANT[base]


# max_epochs of the long fine-tunes -> the epochs, besides the last, whose EMA
# checkpoint the eval family runs on (_add_ft_archs).
LONG_EPOCH_CHECKPOINTS = {32: (2, 4, 8, 16), 128: (8, 16, 32, 64)}


def _add_ft_archs() -> None:
    """The 2026-11-12 fine-tuning sweep of the ext80 fm-spencer-balanced runs
    (create_fm_v2_finetune_jobs.py) as archs of its own: sfno-v2-ft and
    swin-v2.2-v2-ft, 48 runs each (3 parents x 4 ERA5 mixes x 4 LRs). Their
    configs are in run_configs/ft/ and share the ext80 archs' token
    (nc-sfno-v2-ext80, nc-swin-v2.2-v2-ext80), so the two are told apart by
    directory (RUN_CONFIG_SUBDIRS): the ext80 archs read run_configs/ only.
    8 epochs with an EMA checkpoint every epoch: lastema is ema_ckpt_0008.tar,
    and the eval family alone also runs on ema_ckpt_0001.tar ..
    ema_ckpt_0007.tar (--ckpt ema1 .. ema7, EPOCH_CHECKPOINTS). Groups are
    tagged ft-2026-11-12. The models are their ext80 parents' (same data
    config, labels and normalization), so they use the v2 CM4/X-SHiELD suites.

    Its long fine-tunes (ft_long_runs) are four more archs, 9 runs each (3
    parents x ERA5 mixes 25, 70, 100, LR 1e-4): sfno-v2-ft-e32 and
    swin-v2.2-v2-ft-e32 (32 epochs, configs in run_configs/ft-e32/, lastema
    ema_ckpt_0032.tar, eval family also at ema2, ema4, ema8, ema16) and
    sfno-v2-ft-e128 and swin-v2.2-v2-ft-e128 (128 epochs, run_configs/ft-e128/,
    lastema ema_ckpt_0128.tar, eval family also at ema8, ema16, ema32, ema64):
    LONG_EPOCH_CHECKPOINTS of the 16 EMA checkpoints each run saves. Their
    inference groups are tagged ft-e32-2026-11-12 and ft-e128-2026-11-12
    (the training runs are in the ft training groups).
    """
    from create_fm_v2_finetune_jobs import (
        MAX_EPOCHS,
        ema_checkpoint_epochs,
        ft_long_runs,
        ft_runs,
    )

    for run in ft_runs() + ft_long_runs():
        base = "sfno-v2" if run.arch == "nc-sfno-v2" else "swin-v2.2-v2"
        long_tag = "" if run.max_epochs == MAX_EPOCHS else f"-e{run.max_epochs}"
        arch = f"{base}-ft{long_tag}"
        if arch in ARCHS:
            continue
        ARCHS[arch] = run.parent.tag
        RUN_CONFIG_SUBDIRS[arch] = run.path.parent.name
        EXCLUDED_TOKENS_BY_ARCH[arch] = EXCLUDED_TOKENS_BY_ARCH[base]
        LAST_EMA_EPOCHS[arch] = run.max_epochs
        epochs = LONG_EPOCH_CHECKPOINTS.get(
            run.max_epochs, tuple(range(1, run.max_epochs))
        )
        assert set(epochs) < set(ema_checkpoint_epochs(run.max_epochs))
        assert run.max_epochs not in epochs  # that one is lastema
        for epoch in epochs:
            EPOCH_CHECKPOINTS[f"ema{epoch}"] = (
                f"training_checkpoints/ema_ckpt_{epoch:04d}.tar",
                f"-ema{epoch}",
            )
        EPOCH_CHECKPOINT_ARCHS[arch] = tuple(f"ema{epoch}" for epoch in epochs)
        # ace2-fm-sfno-ft-2026-11-12 -> ft-2026-11-12, ft-e32-2026-11-12.
        tag, date = run.group.split("-", 3)[3].split("-", 1)
        GROUP_DATES[arch] = f"{tag}{long_tag}-{date}"
        CM4_XSHIELD_VARIANT[arch] = CM4_XSHIELD_VARIANT[base]


_add_followup_archs()
_add_ft_archs()
# Training labels a run needs for the CM4/X-SHiELD suites to be in-sample; runs
# without them (the v2 fm-era5 arms) get no cm4xshield / cm4-1pct jobs.
CM4_XSHIELD_LABELS = ("cm4", "xshield")

# The 2026-06-26 single/two-dataset baselines (wandb group
# ace2-fm-norm-ablation-2026-06-26) the notebooks compare against, per arch:
# run name -> (training result dataset, eval-suite config in
# inference_configs/). The configs are the suites of their old -bestinf jobs
# (fme eac5362, wandb group ace2-fm-eval-2026-09-28), copied unchanged. The
# swin-v2.2 notebook's baselines are the swin-v2.1 runs.
OLD_RUNS = {
    "sfno": {
        "ace2-fm-nc-sfno-era5-a1": (
            "01M0ZHY0XK03PKWZ5PVVRAGP7W",
            "ace-eval-suite-config-4deg-2026-06-26-old-nc-sfno-era5-a1.yaml",
        ),
        "ace2-fm-nc-sfno-fm-a2-cond": (
            "01M13B36FHZZJQX0A1HW5YJVYC",
            "ace-eval-suite-config-4deg-2026-06-26-old-nc-sfno-fm-a2-cond.yaml",
        ),
        "ace2-fm-nc-sfno-c96-a1": (
            "01M11FKTJ6H2HJ61S3HAWXKQ25",
            "ace-eval-suite-config-4deg-2026-06-26-old-nc-sfno-c96-a1.yaml",
        ),
    },
    "swin-v2.2": {
        "ace2-fm-nc-swin-v2.1-era5-a1": (
            "01M37Q293G4CEMYMP58RWJJN77",
            "ace-eval-suite-config-4deg-2026-06-26-old-nc-swin-v2.1-era5-a1.yaml",
        ),
        "ace2-fm-nc-swin-v2.1-fm-a2-cond": (
            "01M3B08B44195SG3A5RRXDKEF3",
            "ace-eval-suite-config-4deg-2026-06-26-old-nc-swin-v2.1-fm-a2-cond.yaml",
        ),
        "ace2-fm-nc-swin-v2.1-c96-a1": (
            "01M399A3NWG2V9SMA7D5SYHMYR",
            "ace-eval-suite-config-4deg-2026-06-26-old-nc-swin-v2.1-c96-a1.yaml",
        ),
    },
}


def training_config_names(subdir: str = "") -> list[str]:
    """Every training config filename in run_configs/ (all architectures), or
    in its subdirectory `subdir`.
    """
    return sorted(
        path.name
        for path in (RUN_CONFIGS_DIR / subdir).glob(f"{CONFIG_PREFIX}*.yaml")
        if not path.name.endswith(("-finetune.yaml", "-cooldown.yaml"))
    )


def inference_run_names(arch: str = DEFAULT_ARCH) -> list[str]:
    """Job names of the training runs of `arch` (ARCHS) that get inference
    jobs.
    """
    if arch in EXPLICIT_RUNS:
        return list(EXPLICIT_RUNS[arch])
    if arch in SINGLE_SOURCE_ARCH_ARMS:
        return [
            run.job_name
            for run in c96amip_runs((SINGLE_SOURCE_ARCH_ARMS[arch],))
            if run.arch == ARCHS[arch]
        ]
    prefix = f"{CONFIG_PREFIX}{ARCHS[arch]}-fm-"
    excluded = EXCLUDED_TOKENS_BY_ARCH.get(arch, EXCLUDED_TOKENS)
    return [
        config_to_job_name(name)
        for name in training_config_names(RUN_CONFIG_SUBDIRS.get(arch, ""))
        if name.startswith(prefix) and not any(token in name for token in excluded)
    ]


def run_config_path(run: str) -> pathlib.Path:
    """Training config of the run named `run`: in run_configs/ or, if not
    there, in one of its RUN_CONFIG_SUBDIRS.
    """
    name = f"{CONFIG_PREFIX}{run.removeprefix(WANDB_PREFIX)}.yaml"
    for subdir in sorted(set(RUN_CONFIG_SUBDIRS.values())):
        if (RUN_CONFIGS_DIR / subdir / name).exists():
            return RUN_CONFIGS_DIR / subdir / name
    return RUN_CONFIGS_DIR / name


def run_train_labels(run: str) -> set[str]:
    """Labels of every train_loader dataset of `run`'s training config."""
    cfg = yaml.safe_load(run_config_path(run).read_text())
    return {
        label
        for dataset in cfg["train_loader"]["dataset"]["concat"]
        for label in dataset.get("labels", [])
    }


def checkpoint_path(ckpt: str, arch: str = DEFAULT_ARCH) -> str:
    """File in a training result dataset that --ckpt `ckpt` mounts for `arch`
    (CHECKPOINTS, with the last EMA epoch from LAST_EMA_EPOCHS, or
    EPOCH_CHECKPOINTS).
    """
    if ckpt in EPOCH_CHECKPOINTS:
        return EPOCH_CHECKPOINTS[ckpt][0]
    path = CHECKPOINTS[ckpt][0]
    if ckpt == "lastema" and arch in LAST_EMA_EPOCHS:
        path = f"training_checkpoints/ema_ckpt_{LAST_EMA_EPOCHS[arch]:04d}.tar"
    return path


def checkpoint_suffix(ckpt: str) -> str:
    """Job-name suffix of --ckpt `ckpt` (CHECKPOINTS or EPOCH_CHECKPOINTS)."""
    return (CHECKPOINTS | EPOCH_CHECKPOINTS)[ckpt][1]


def arch_checkpoints(arch: str, family: str | None = None) -> list[str]:
    """The --ckpt choices `arch` has jobs at, in `family` (default: in any
    family): CHECKPOINTS, then the arch's EPOCH_CHECKPOINT_ARCHS for the
    EPOCH_CHECKPOINT_FAMILIES.
    """
    ckpts = list(CHECKPOINTS)
    if family is None or family in EPOCH_CHECKPOINT_FAMILIES:
        ckpts += EPOCH_CHECKPOINT_ARCHS.get(arch, ())
    return ckpts


def anneal_run_names() -> list[str]:
    """Job names of the anneal runs in run_configs/anneal/ (smoke tests left
    out), from the JOB_NAME line create_anneal_jobs.py writes in each header.
    """
    from create_anneal_jobs import ANNEAL_DIR, read_header

    return sorted(
        read_header(path)["JOB_NAME"]
        for path in ANNEAL_DIR.glob(f"{CONFIG_PREFIX}*.yaml")
        if not path.stem.endswith("-smoke")
    )


def all_training_run_names() -> list[str]:
    """Every training run of update_beaker_map.py: run_configs/ and the
    anneal runs. Inference families use inference_run_names, which has no
    anneal runs.
    """
    return [
        config_to_job_name(name) for name in training_config_names()
    ] + anneal_run_names()


def finished_runs(
    run_names: list[str],
    experiments: dict[str, NamedExperiment] | None = None,
) -> tuple[dict[str, str], dict[str, str]]:
    """Split `run_names` by Beaker state.

    Returns (run -> result dataset id) for runs whose experiment succeeded and
    has a result dataset, and (run -> reason) for the rest.
    """
    if experiments is None:
        experiments = fetch_experiments_by_name()
    ready: dict[str, str] = {}
    skipped: dict[str, str] = {}
    for name in run_names:
        named = experiments.get(name)
        if named is None:
            skipped[name] = "no Beaker experiment"
        elif named.status != OK:
            skipped[name] = f"Beaker status {named.status} ({named.id})"
        elif named.result_dataset is None:
            skipped[name] = f"succeeded but no result dataset ({named.id})"
        else:
            ready[name] = named.result_dataset
    return ready, skipped
