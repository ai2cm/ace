"""Generate the run-agnostic inference configs for the 2026-10-19 FM runs.

Every config mounts its checkpoint at /ckpt.tar (supplied per run by
submit_inference_jobs.py), so one config serves every training run. Configs
are written to inference_configs/. Families:

eval
    ``ace-eval-suite-config-4deg-2026-06-26-windows.yaml``: an evaluator suite
    (run_eval_suite.py) reproducing the 2026-06-26 eval suite's test windows.
    Its entries are the inline inference entries of the 2026-06-26 nc-sfno
    fm-a2-cond training config (inference_sources/), with names, windows, step
    counts and aggregators kept and the SHiELD label ``amip`` renamed ``c96``,
    the label the 2026-10-19 runs give every SHiELD C96 dataset. The loader
    form is unchanged: the ERA5 and AMIP stores and their variable set are
    those the 2026-10-19 runs train on. No data writer, as in the old suite.

cm4xshield / cm4-1pct
    ``ace-eval-suite-config-4deg-cm4-xshield.yaml`` and
    ``ace-eval-suite-config-4deg-cm4-1pct.yaml``: in-sample evaluator suites
    on the CM4, AM4 random-CO2 and X-SHiELD stores the 2026-10-19 runs train
    on. Each dataset entry is copied from the training config's train_loader
    (renamed_variables, the 1e-6 CO2 rescale, derived ocean_fraction, label)
    without its time subset; the aggregator is the training config's
    ``10year_oosample_varying_co2_c96`` entry's. The 140-year 1pctCO2 run is
    its own suite so it does not hold up the others. The sfno-v2 and
    swin-v2.2-v2 runs (2026-11-09) get their own variant,
    ``...-cm4-xshield-v2.yaml`` and ``...-cm4-1pct-v2.yaml``
    (CM4_XSHIELD_VARIANTS): its dataset entries are
    copied from a v2 run config, so they carry the v2 runs'
    ``sht_roundtrip_variables: [HGTsfc]``, and its aggregator is the v2
    ``10year_oosample_varying_co2_era5`` entry's (the v2 runs have no c96
    10-year entry; the two aggregators are equal).

sst
    ``ace-inference-sst-config-4deg-{grid}-{label}-{level}.yaml``: free runs
    with SST shifted by a constant 0/2/4 K on ERA5 (label era5) and on AMIP
    ic_0001 (label c96), ported from the 2026-06-26 generate_sst_configs.py
    best-inference sweep, but writing monthly netCDF only (no daily
    prediction files), as its epoch sweep did.

paper-som / paper-era5
    ``ace-paper-{kind}-config-4deg.yaml``: six kinds ported from the
    2026-06-26 generate_paper_configs.py (see PAPER_KINDS). The SHiELD-SOM
    kinds are labeled c96 (the 2026-06-06 ``som`` label is folded into c96 in
    the 2026-10-19 vocabulary), the ERA5 kinds era5. Every ``ens`` kind is one
    evaluator with 36 initial conditions, so one job per run.

1deg variants (eval and sst only; the 1deg, 6-hourly SFNO v2 runs, --arch
sfno-v2-1deg)
    ``ace-eval-suite-config-1deg-2026-06-26-windows.yaml`` and
    ``ace-inference-sst-config-1deg-{grid}-{label}-{level}.yaml``: the 4deg
    configs above converted by to_1deg (ONE_DEG_*): each 4deg daily store
    replaced by the 1deg 6-hourly store the 1deg training configs read
    (ONE_DEG_STORES); every n_forward_steps and aggregator step (step_means,
    ensembles) x4, so durations are unchanged (day_5 is step 20); initial
    condition times, labels, SST shifts and n_ensemble_per_ic (8 on the
    weather entries) unchanged; forward_steps_in_memory at most 40, as in the
    1deg training configs' inline inference. The C96 AMIP constant-CO2 entries
    read the Weka copy of its 1deg dataset (ONE_DEG_STORES). The configs carry
    ``# arg: --env FME_COMPILE_MODE=default`` (read by run-ace-inference-job.sh)
    to compile without CUDA graphs, as the 1deg training runs do. The 64
    samples (8 initial conditions x 8 members) of a weather entry do not fit
    one 80 GiB GPU at 1deg, so the eval suite carries ``# gpus: 4``
    (one_deg_gpus, ONE_DEG_MAX_SAMPLES_PER_GPU): run-ace-inference-job.sh runs
    it on 4 GPUs under torchrun, the evaluator splitting each entry's initial
    conditions over the ranks (2 per GPU, 16 samples on the weather entries).

Usage:
    python generate_inference_configs.py [--family FAMILY ...] [--out-dir DIR]
"""

import argparse
import copy
import pathlib
from collections.abc import Callable

import yaml
from _inference_common import (
    ARCH_FAMILIES,
    ARCH_RESOLUTIONS,
    ARCHS,
    CM4_XSHIELD_ARCHS,
    CM4_XSHIELD_LABELS,
    CM4_XSHIELD_VARIANT,
    DEFAULT_RESOLUTION,
    INFERENCE_CONFIGS_DIR,
    MOUNTED_CHECKPOINT_PATH,
    SINGLE_SOURCE_ARCH_ARMS,
    V3_ARCH,
    WANDB_ENTITY,
    WANDB_PROJECT,
    inference_run_names,
    run_config_path,
    run_train_labels,
)
from submit_fm_jobs import RUN_CONFIGS_DIR

HERE = pathlib.Path(__file__).parent
EXP_DIR = HERE.parent  # experiment root (configs, records); scripts live in scripts/

# The training config the CM4/X-SHiELD loader entries and aggregator are copied
# from. Every nc-sfno four-source config shares them (checked by
# check_shared_sources); they differ in seed, masking and label balancing only.
# The 2026-10-19 run configs are no longer in run_configs/; their balanced
# parent in base_configs/ has the same entries (the suites it generates are
# identical to those generated from the old ...-s0-maskon run config).
SOURCE_RUN_CONFIG = (
    EXP_DIR
    / "base_configs"
    / (
        "ace-train-config-4deg-nc-sfno-fm-a2-cond-era5-c96-piC-1pct-cm4-xshield"
        "-balanced.yaml"
    )
)
V2_SOURCE_RUN_CONFIG = RUN_CONFIGS_DIR / (
    "ace-train-config-4deg-nc-sfno-v2-fm-balanced-s0-maskoff.yaml"
)
OLD_INLINE_INFERENCE = (
    EXP_DIR
    / "inference_sources"
    / "2026-06-26-nc-sfno-fm-a2-cond-inline-inference.yaml"
)
TEN_YEAR_AGGREGATOR_ENTRY = "10year_oosample_varying_co2_c96"
V2_TEN_YEAR_AGGREGATOR_ENTRY = "10year_oosample_varying_co2_era5"
# CM4/X-SHiELD suite variant (_inference_common.CM4_XSHIELD_VARIANT; "" for
# the 2026-10-19 archs) -> (training config its loader entries are copied
# from, inline inference entry its aggregator, forward_steps_in_memory and
# num_data_workers are copied from, config filename suffix).
CM4_XSHIELD_VARIANTS = {
    "": (SOURCE_RUN_CONFIG, TEN_YEAR_AGGREGATOR_ENTRY, ""),
    "v2": (V2_SOURCE_RUN_CONFIG, V2_TEN_YEAR_AGGREGATOR_ENTRY, "-v2"),
    "v3-c3": (
        RUN_CONFIGS_DIR
        / (
            "ace-train-config-4deg-nc-sfno-v3-fm-e3sm-balanced"
            "-c3-cellloss-s0-maskoff.yaml"
        ),
        V2_TEN_YEAR_AGGREGATOR_ENTRY,
        "-v3-c3",
    ),
}

# 2026-06-26 label -> 2026-10-19 label. Every 2026-06-26 SHiELD label (amip,
# ramped, som) is c96 now.
LABEL_RENAMES = {"amip": "c96", "ramped": "c96", "som": "c96", "era5": "era5"}

EVAL_SUITE_PREFIX = "ace-eval-suite-config-4deg-"
SST_CONFIG_PREFIX = "ace-inference-sst-config-4deg-"
PAPER_CONFIG_PREFIX = "ace-paper-"

EVAL_SUITE_CONFIGS = {
    "eval": f"{EVAL_SUITE_PREFIX}2026-06-26-windows.yaml",
    "cm4xshield": f"{EVAL_SUITE_PREFIX}cm4-xshield.yaml",
    "cm4-1pct": f"{EVAL_SUITE_PREFIX}cm4-1pct.yaml",
}
V3_C3_EVAL_CONFIG = f"{EVAL_SUITE_PREFIX}2026-06-26-windows-v3-c3.yaml"
CM4_XSHIELD_FAMILIES = ("cm4xshield", "cm4-1pct")


def is_v3_c3(arch: str, run: str | None) -> bool:
    return arch == V3_ARCH and run is not None and "-c3-" in run


def _cm4_xshield_variant(arch: str, run: str | None) -> str:
    if arch in SINGLE_SOURCE_ARCH_ARMS:
        return "v2"
    if arch == V3_ARCH:
        return "v3-c3" if is_v3_c3(arch, run) else "v2"
    return CM4_XSHIELD_VARIANT.get(arch, "")


def eval_suite_config(family: str, variant: str = "") -> str:
    """Config filename of an eval-suite family; the CM4/X-SHiELD families
    get the variant's suffix (CM4_XSHIELD_VARIANTS).
    """
    filename = EVAL_SUITE_CONFIGS[family]
    if family not in CM4_XSHIELD_FAMILIES:
        return filename
    suffix = CM4_XSHIELD_VARIANTS[variant][2]
    return filename.removesuffix(".yaml") + f"{suffix}.yaml"


def arch_families(arch: str) -> tuple[str, ...]:
    """The families `arch` has configs for (_inference_common.ARCH_FAMILIES,
    default all).
    """
    return ARCH_FAMILIES.get(arch, FAMILIES)


def check_arch_family(arch: str, family: str) -> None:
    """Fail if `arch` has no configs of `family` (e.g. a 1deg arch and a
    family with 4deg configs only).
    """
    if family not in arch_families(arch):
        resolution = ARCH_RESOLUTIONS.get(arch, DEFAULT_RESOLUTION)
        raise ValueError(
            f"family {family!r} has no {resolution} configs, so is unavailable "
            f"for --arch {arch}; its families: {', '.join(arch_families(arch))}"
        )


def config_for_resolution(filename: str, resolution: str) -> str:
    """4deg config `filename` at `resolution`: "-4deg-" replaced by e.g.
    "-1deg-".
    """
    if resolution == DEFAULT_RESOLUTION:
        return filename
    tag = f"-{DEFAULT_RESOLUTION}-"
    if tag not in filename:
        raise ValueError(f"{filename} has no {tag} to replace")
    return filename.replace(tag, f"-{resolution}-", 1)


def arch_config(filename: str, arch: str) -> str:
    """4deg config `filename` at `arch`'s resolution (ARCH_RESOLUTIONS)."""
    return config_for_resolution(
        filename, ARCH_RESOLUTIONS.get(arch, DEFAULT_RESOLUTION)
    )


def arch_eval_suite_config(family: str, arch: str, run: str | None = None) -> str:
    """Config filename of an eval-suite family for the runs of `arch`."""
    check_arch_family(arch, family)
    if family == "eval" and is_v3_c3(arch, run):
        return V3_C3_EVAL_CONFIG
    return arch_config(eval_suite_config(family, _cm4_xshield_variant(arch, run)), arch)


def arch_sst_config(grid: str, level: str, arch: str, run: str | None = None) -> str:
    """Config filename of one sst job of `arch`'s run `run`."""
    check_arch_family(arch, "sst")
    return arch_config(sst_config_filename(grid, level, c3=is_v3_c3(arch, run)), arch)


def _logging() -> dict:
    return {
        "project": WANDB_PROJECT,
        "entity": WANDB_ENTITY,
        "log_to_screen": True,
        "log_to_file": True,
        "log_to_wandb": True,
    }


def _no_files() -> dict:
    return {"save_prediction_files": False, "save_monthly_files": False}


def _load_yaml(path: pathlib.Path) -> dict:
    with path.open() as f:
        return yaml.safe_load(f)


def _dump(cfg: dict, path: pathlib.Path, header: str = "") -> None:
    class _NoAliasDumper(yaml.SafeDumper):
        def ignore_aliases(self, data):
            return True

    path.parent.mkdir(parents=True, exist_ok=True)
    text = yaml.dump(
        cfg, Dumper=_NoAliasDumper, default_flow_style=False, sort_keys=False
    )
    path.write_text(header + text)
    shown = path.relative_to(EXP_DIR) if path.is_relative_to(EXP_DIR) else path
    print(f"Wrote {shown}")


WEKA_ROOT = "/climate-default"


def weka_mounts(cfg: object) -> list[str]:
    """/climate-default/<store> of every dataset in `cfg` that names its store
    only as data_path /climate-default + file_pattern <store> (the ERA5 zarr),
    sorted. The agent VM's gantry shim mounts only the /climate-default/<dir>
    paths written out in the command or the configs it names, so _header
    writes these out in WEKA_MOUNT comments, as the training configs do.
    """
    found: set[str] = set()

    def walk(node: object) -> None:
        if isinstance(node, dict):
            if node.get("data_path") == WEKA_ROOT and "file_pattern" in node:
                store = str(node["file_pattern"]).split("/")[0]
                if not any(c in store for c in "*?["):
                    found.add(f"{WEKA_ROOT}/{store}")
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(cfg)
    return sorted(found)


def _header(cfg: dict, gantry_args: tuple[str, ...] = (), gpus: int = 1) -> str:
    """The generated-file header: WEKA_MOUNT comments, `# arg:` lines (extra
    gantry arguments) and, for more than one GPU, a `# gpus:` line (the GPU
    count, run under torchrun), both read by run-ace-inference-job.sh.
    """
    lines = ["# Generated by generate_inference_configs.py; do not edit by hand."]
    lines += [f"# WEKA_MOUNT: {mount}" for mount in weka_mounts(cfg)]
    lines += [f"# arg: {arg}" for arg in gantry_args]
    if gpus > 1:
        lines.append(f"# gpus: {gpus}")
    return "\n".join(lines) + "\n"


# --- evaluator suites -----------------------------------------------------------


def _suite_entry(
    name: str,
    *,
    loader: dict,
    n_forward_steps: int,
    forward_steps_in_memory: int,
    aggregator: dict,
    n_ensemble_per_ic: int = 1,
) -> dict:
    """One evaluator of a suite; ported from the 2026-06-26
    generate_eval_configs._build_eval_config.
    """
    return {
        "name": name,
        "config": {
            "experiment_dir": f"/results/{name}",
            "n_forward_steps": n_forward_steps,
            "forward_steps_in_memory": forward_steps_in_memory,
            "checkpoint_path": MOUNTED_CHECKPOINT_PATH,
            "logging": _logging(),
            "loader": loader,
            "aggregator": aggregator,
            "data_writer": _no_files(),
            "n_ensemble_per_ic": n_ensemble_per_ic,
            # Training mixes datasets on different vertical grids via
            # strict:false and pins the first concat member's coordinate into
            # the checkpoint; the standalone evaluator checks compatibility,
            # so allow the same mismatch here.
            "allow_incompatible_dataset": True,
        },
    }


def _suite(entries: list[dict]) -> dict:
    return {"experiment_dir": "/results", "logging": _logging(), "inferences": entries}


def _relabel(dataset: dict, label_renames: dict[str, str]) -> dict:
    dataset = copy.deepcopy(dataset)
    if "labels" in dataset:
        dataset["labels"] = [label_renames[label] for label in dataset["labels"]]
    for key in ("concat", "merge"):
        if key in dataset:
            dataset[key] = [_relabel(d, label_renames) for d in dataset[key]]
    return dataset


def build_eval_suite(label_renames: dict[str, str] = LABEL_RENAMES) -> dict:
    """The 2026-06-26 eval-suite windows on the 2026-10-19 checkpoints."""
    old_entries = _load_yaml(OLD_INLINE_INFERENCE)["inference"]
    entries = []
    for old in old_entries:
        loader = copy.deepcopy(old["loader"])
        loader["dataset"] = _relabel(loader["dataset"], label_renames)
        entries.append(
            _suite_entry(
                old["name"],
                loader=loader,
                n_forward_steps=old["n_forward_steps"],
                forward_steps_in_memory=old["forward_steps_in_memory"],
                aggregator=copy.deepcopy(old.get("aggregator", {})),
                n_ensemble_per_ic=old.get("n_ensemble_per_ic", 1),
            )
        )
    return _suite(entries)


def _train_dataset(train_cfg: dict, file_pattern: str) -> dict:
    """The train_loader concat member reading `file_pattern`, without subset."""
    matches = [
        d
        for d in train_cfg["train_loader"]["dataset"]["concat"]
        if d["file_pattern"] == file_pattern
    ]
    if len(matches) != 1:
        raise ValueError(f"expected one train dataset {file_pattern!r}, got {matches}")
    dataset = copy.deepcopy(matches[0])
    dataset.pop("subset", None)
    return dataset


def _ten_year_entry(train_cfg: dict, name: str = TEN_YEAR_AGGREGATOR_ENTRY) -> dict:
    for entry in train_cfg["inference"]:
        if entry["name"] == name:
            return entry
    raise ValueError(f"no {name!r} inline inference entry")


CM4_PICONTROL = "2026-06-19-CM4-piControl-atmosphere-land-4deg-8layer-200yr.zarr"
CM4_1PCT = "2026-06-19-CM4-1pctCO2-atmosphere-land-4deg-8layer-140yr.zarr"
AM4_RANDOM_CO2 = "random-CO2-{co2}-ic_0003.zarr"
XSHIELD = "2025-09-11-X-SHiELD-AMIP-4deg-8layer-11yr.zarr"

# Step counts from cm4-xshield-dataset-audit.md (daily copies): piControl
# 73,000 days, noleap from year 0151; 1pctCO2 51,100 days, noleap 0001-0141;
# AM4 random CO2 1,917 days per store; X-SHiELD 4,020 days, julian,
# 2013-01-02 .. 2024-01-04 (2013 is spin-up, left out of its stats).
CM4_PICONTROL_10YEAR_STEPS = 3650  # ten noleap years
CM4_PICONTROL_N_IC = 8
AM4_RANDOM_CO2_STEPS = 1916  # whole store from its first time
CM4_1PCT_STEPS = 51099  # whole store from its first time
XSHIELD_10YEAR_STEPS = 3652  # 2014-01-01 .. 2024-01-01
# Only four daily ICs fit: the store ends 2024-01-04.
XSHIELD_START_TIMES = [f"2014-01-0{day}T00:00:00" for day in range(1, 5)]


def _cm4_xshield_entries(
    train_cfg: dict, include_1pct: bool, ten_year_name: str
) -> list[dict]:
    ten_year = _ten_year_entry(train_cfg, ten_year_name)
    aggregator = copy.deepcopy(ten_year["aggregator"])
    fsim = ten_year["forward_steps_in_memory"]
    workers = ten_year["loader"].get("num_data_workers", 4)

    def loader(file_pattern: str, start_indices: dict) -> dict:
        return {
            "dataset": _train_dataset(train_cfg, file_pattern),
            "start_indices": start_indices,
            "num_data_workers": workers,
        }

    if include_1pct:
        return [
            _suite_entry(
                "cm4_1pctco2_140year",
                loader=loader(CM4_1PCT, {"first": 0, "n_initial_conditions": 1}),
                n_forward_steps=CM4_1PCT_STEPS,
                forward_steps_in_memory=fsim,
                aggregator=aggregator,
            )
        ]
    entries = [
        _suite_entry(
            "cm4_picontrol_10year",
            loader=loader(
                CM4_PICONTROL,
                {"first": 0, "n_initial_conditions": CM4_PICONTROL_N_IC, "interval": 1},
            ),
            n_forward_steps=CM4_PICONTROL_10YEAR_STEPS,
            forward_steps_in_memory=fsim,
            aggregator=copy.deepcopy(aggregator),
        )
    ]
    for co2 in ("1x", "2x", "4x"):
        entries.append(
            _suite_entry(
                f"am4_random_co2_{co2}_ic0003",
                loader=loader(
                    AM4_RANDOM_CO2.format(co2=f"{co2}CO2"),
                    {"first": 0, "n_initial_conditions": 1},
                ),
                n_forward_steps=AM4_RANDOM_CO2_STEPS,
                forward_steps_in_memory=fsim,
                aggregator=copy.deepcopy(aggregator),
            )
        )
    entries.append(
        _suite_entry(
            "xshield_10year",
            loader=loader(XSHIELD, {"times": list(XSHIELD_START_TIMES)}),
            n_forward_steps=XSHIELD_10YEAR_STEPS,
            forward_steps_in_memory=fsim,
            aggregator=copy.deepcopy(aggregator),
        )
    )
    return entries


def build_cm4_xshield_suite(variant: str = "") -> dict:
    source, ten_year_name, _ = CM4_XSHIELD_VARIANTS[variant]
    return _suite(_cm4_xshield_entries(_load_yaml(source), False, ten_year_name))


def build_cm4_1pct_suite(variant: str = "") -> dict:
    source, ten_year_name, _ = CM4_XSHIELD_VARIANTS[variant]
    return _suite(_cm4_xshield_entries(_load_yaml(source), True, ten_year_name))


def check_shared_sources(run_config_paths: list[pathlib.Path], variant: str) -> None:
    """Fail unless every run config shares its variant's source config's
    (CM4_XSHIELD_VARIANTS) CM4/X-SHiELD loader entries and 10-year aggregator,
    so one suite fits all runs.
    """
    source, ten_year_name, _ = CM4_XSHIELD_VARIANTS[variant]
    reference = _load_yaml(source)
    patterns = [CM4_PICONTROL, CM4_1PCT, XSHIELD] + [
        AM4_RANDOM_CO2.format(co2=f"{c}CO2") for c in ("1x", "2x", "4x")
    ]
    for path in run_config_paths:
        cfg = _load_yaml(path)
        for pattern in patterns:
            if _train_dataset(cfg, pattern) != _train_dataset(reference, pattern):
                raise ValueError(f"{path.name}: {pattern} entry differs")
        if (
            _ten_year_entry(cfg, ten_year_name)["aggregator"]
            != _ten_year_entry(reference, ten_year_name)["aggregator"]
        ):
            raise ValueError(f"{path.name}: 10-year aggregator differs")


def cm4_xshield_runs(arch: str) -> list[str]:
    """Runs of `arch` trained on every CM4_XSHIELD_LABELS label, the ones
    that get cm4xshield / cm4-1pct jobs.
    """
    if arch in CM4_XSHIELD_ARCHS:
        # Every sfno-v3 run trains on these datasets (the C3 ones with
        # source-specific labels), as does every 5-source v3 grid run.
        return inference_run_names(arch)
    if arch in SINGLE_SOURCE_ARCH_ARMS:
        # Trained on one source: their CM4/X-SHiELD suites are out of sample.
        return []
    if not set(CM4_XSHIELD_FAMILIES) <= set(arch_families(arch)):
        # No CM4/X-SHiELD suites at the arch's resolution (the 1deg arch).
        return []
    return [
        run
        for run in inference_run_names(arch)
        if set(CM4_XSHIELD_LABELS) <= run_train_labels(run)
    ]


# --- SST perturbations ------------------------------------------------------------

SST_PERTURBATIONS = {"p0k": 0.0, "p2k": 2.0, "p4k": 4.0}
SST_FORWARD_STEPS_IN_MEMORY = 73
SST_INITIAL_CONDITION_TIME = "1979-01-01T00:00:00"
# grid -> (data_path, file_pattern, n_forward_steps, label). Step counts are the
# 2026-06-26 sweep's (long_46year for ERA5, long_43year for AMIP).
SST_GRIDS = {
    "era5": (
        "/climate-default",
        "2026-04-17-era5-4deg-8layer-daily-1940-2025.zarr",
        16794,
        "era5",
    ),
    "c96": (
        "/climate-default/"
        "2026-01-28-vertically-resolved-c96-4deg-daily-shield-amip-ensemble-dataset",
        "ic_0001.zarr",
        15683,
        "c96",
    ),
}


def sst_config_filename(grid: str, level: str, *, c3: bool = False) -> str:
    label = "amip" if c3 and grid == "c96" else SST_GRIDS[grid][3]
    return f"{SST_CONFIG_PREFIX}{grid}-{label}-{level}.yaml"


def build_sst_config(grid: str, level: str, *, c3: bool = False) -> dict:
    data_path, file_pattern, n_steps, label = SST_GRIDS[grid]
    if c3 and grid == "c96":
        label = "amip"
    return {
        "checkpoint_path": MOUNTED_CHECKPOINT_PATH,
        "allow_incompatible_dataset": True,
        "experiment_dir": "/results",
        "n_forward_steps": n_steps,
        "forward_steps_in_memory": SST_FORWARD_STEPS_IN_MEMORY,
        # Sets the label on the initial condition and every forcing window.
        "labels": [label],
        # No daily prediction files (~15 GiB per job, unread); monthly means
        # only. The aggregator's diagnostics (annual_diagnostics.nc,
        # time_mean_diagnostics.nc, ...) are written regardless.
        "data_writer": {"save_monthly_files": True, "save_prediction_files": False},
        "initial_condition": {
            "path": f"{data_path}/{file_pattern}",
            "engine": "zarr",
            "start_indices": {"times": [SST_INITIAL_CONDITION_TIME]},
        },
        "forcing_loader": {
            "dataset": {
                "data_path": data_path,
                "file_pattern": file_pattern,
                "engine": "zarr",
            },
            "num_data_workers": 4,
            "perturbations": {
                "sst": [
                    {
                        "type": "constant",
                        "config": {"amplitude": SST_PERTURBATIONS[level]},
                    }
                ]
            },
        },
        "logging": {"project": WANDB_PROJECT, "entity": WANDB_ENTITY},
    }


# --- 1deg variants -------------------------------------------------------------------

ONE_DEG = "1deg"
# 4deg (data_path, file_pattern) -> 1deg 6-hourly one: for ERA5 and AMIP
# ic_0001, the stores the 1deg training configs
# (base_configs/ace-train-config-1deg-nc-sfno-v2-*.yaml) read; for the C96 AMIP
# constant-CO2 run, the Weka copy of its 1deg dataset
# (gs://vcm-ml-intermediate/2025-12-17-vertically-resolved-c96-1deg-shield-amip-
# constant-co2-dataset, scripts/data_process/configs/
# shield-amip-constant-co2-c96-1deg-8layer.yaml; the Weka directory name is cut
# to "...-data"): 6-hourly 1978-10-01T06 to 2021-12-16T12 on the 180 x 360
# grid, with global_mean_co2 and every variable the 1deg models read.
ONE_DEG_STORES: dict[tuple[str, str], tuple[str, str]] = {
    ("/climate-default", "2026-04-17-era5-4deg-8layer-daily-1940-2025.zarr"): (
        "/climate-default",
        "2026-03-19-era5-1deg-8layer-1940-2025.zarr",
    ),
    (
        "/climate-default/"
        "2026-01-28-vertically-resolved-c96-4deg-daily-shield-amip-ensemble-dataset",
        "ic_0001.zarr",
    ): (
        "/climate-default/"
        "2026-06-08-vertically-resolved-c96-1deg-shield-amip-ensemble-dataset",
        "ic_0001.zarr",
    ),
    (
        "/climate-default/"
        "2026-07-01-vertically-resolved-c96-4deg-daily-shield-amip-constant-co2-dataset",
        "AMIP-constant-CO2.zarr",
    ): (
        "/climate-default/"
        "2025-12-17-vertically-resolved-c96-1deg-shield-amip-constant-co2-data",
        "AMIP-constant-CO2.zarr",
    ),
}
ONE_DEG_STEPS_PER_DAY = 4  # 6-hourly
# The 1deg training configs' inline inference: forward_steps_in_memory 40 on
# the long runs, 5 on the weather ones.
ONE_DEG_MAX_FORWARD_STEPS_IN_MEMORY = 40
# Peak GPU memory of the 1deg SFNO v2 weather entries (forward_steps_in_memory
# 5) on one 80 GiB H100 under FME_COMPILE_MODE=default (Beaker
# 01M8VZH90NC402ST8XKDTE1SJ7, ace2-fm-1deg-nc-sfno-v2-fm-e3sm-balanced-s0):
# 16 samples (8 initial conditions x 2 members) 45.5 GiB allocated / 59.6 GiB
# reserved, 32 samples 68.7 / 78.1 GiB (~1.45 GiB per sample); 64 samples (an
# 8-member weather entry, ~115 GiB) run out of memory. The evaluator
# splits the initial conditions over data-parallel ranks (torchrun), each rank
# running all members of its initial conditions; the 1deg suite gets the fewest
# GPUs (dividing every entry's initial conditions) that give each GPU at most
# ONE_DEG_MAX_SAMPLES_PER_GPU samples (one_deg_gpus).
ONE_DEG_MAX_SAMPLES_PER_GPU = 16
# Compile without CUDA graphs, as the 1deg training runs
# (create_fm_1deg_jobs.header): their memory pools do not fit at 1deg.
ONE_DEG_GANTRY_ARGS = ("--env FME_COMPILE_MODE=default",)


def _store_1deg(data_path: str, file_pattern: str) -> tuple[str, str]:
    key = (data_path, file_pattern)
    if key not in ONE_DEG_STORES:
        raise ValueError(f"no 1deg store known for {data_path}/{file_pattern}")
    return ONE_DEG_STORES[key]


def _dataset_1deg(dataset: dict) -> dict:
    """`dataset` reading the 1deg stores."""
    dataset = copy.deepcopy(dataset)
    for key in ("concat", "merge"):
        if key in dataset:
            dataset[key] = [_dataset_1deg(d) for d in dataset[key]]
            return dataset
    dataset["data_path"], dataset["file_pattern"] = _store_1deg(
        dataset["data_path"], dataset["file_pattern"]
    )
    return dataset


def _steps_1deg(n: int) -> int:
    return n * ONE_DEG_STEPS_PER_DAY


def _aggregator_1deg(aggregator: dict) -> dict:
    """`aggregator` with every `step` (step_means, ensembles) in 6-hourly
    steps; any other step-like key is an error, so none is left daily.
    """
    aggregator = copy.deepcopy(aggregator)

    def walk(node: object) -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                if key == "step":
                    node[key] = _steps_1deg(value)
                elif "step" in key and key != "step_means":
                    raise ValueError(f"aggregator key {key!r} not converted to 1deg")
                else:
                    walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(aggregator)
    return aggregator


def _check_time_start_indices(start_indices: dict) -> None:
    # Index-based start indices would need converting to 6-hourly too.
    if set(start_indices) != {"times"}:
        raise ValueError(f"only time start indices convert to 1deg: {start_indices}")


def _fsim_1deg(forward_steps_in_memory: int) -> int:
    return min(forward_steps_in_memory, ONE_DEG_MAX_FORWARD_STEPS_IN_MEMORY)


def _n_initial_conditions(cfg: dict) -> int:
    start_indices = cfg["loader"]["start_indices"]
    _check_time_start_indices(start_indices)
    return len(start_indices["times"])


def one_deg_gpus(suite: dict) -> int:
    """GPUs for the 1deg evaluator suite `suite`: the fewest that divide every
    entry's initial conditions and give each GPU at most
    ONE_DEG_MAX_SAMPLES_PER_GPU samples (initial conditions x members).
    """
    entries = [e["config"] for e in suite["inferences"]]
    n_ics = [_n_initial_conditions(cfg) for cfg in entries]
    samples = max(n_ic * cfg["n_ensemble_per_ic"] for n_ic, cfg in zip(n_ics, entries))
    for gpus in range(1, min(n_ics) + 1):
        if all(n % gpus == 0 for n in n_ics) and (
            samples <= gpus * ONE_DEG_MAX_SAMPLES_PER_GPU
        ):
            return gpus
    raise ValueError(f"no GPU count fits {samples} samples over {n_ics} ICs")


def suite_to_1deg(suite: dict) -> dict:
    """4deg evaluator suite `suite` on the 1deg stores."""
    entries = []
    for entry in suite["inferences"]:
        cfg = copy.deepcopy(entry["config"])
        cfg["loader"]["dataset"] = _dataset_1deg(cfg["loader"]["dataset"])
        _check_time_start_indices(cfg["loader"]["start_indices"])
        cfg["n_forward_steps"] = _steps_1deg(cfg["n_forward_steps"])
        cfg["forward_steps_in_memory"] = _fsim_1deg(cfg["forward_steps_in_memory"])
        cfg["aggregator"] = _aggregator_1deg(cfg["aggregator"])
        entries.append({**entry, "config": cfg})
    return {**suite, "inferences": entries}


def sst_to_1deg(cfg: dict) -> dict:
    """4deg SST inference config `cfg` on the 1deg stores."""
    cfg = copy.deepcopy(cfg)
    forcing = cfg["forcing_loader"]["dataset"]
    store = _store_1deg(forcing["data_path"], forcing["file_pattern"])
    assert cfg["initial_condition"]["path"] == "/".join(
        (forcing["data_path"], forcing["file_pattern"])
    )
    forcing["data_path"], forcing["file_pattern"] = store
    cfg["initial_condition"]["path"] = "/".join(store)
    _check_time_start_indices(cfg["initial_condition"]["start_indices"])
    cfg["n_forward_steps"] = _steps_1deg(cfg["n_forward_steps"])
    cfg["forward_steps_in_memory"] = _fsim_1deg(cfg["forward_steps_in_memory"])
    return cfg


def one_deg_configs(family: str, configs: dict[str, dict]) -> dict[str, dict]:
    """The 1deg configs of `family` (eval, sst), from its 4deg `configs`."""
    if family == "eval":
        suite = suite_to_1deg(configs[EVAL_SUITE_CONFIGS["eval"]])
        return {config_for_resolution(EVAL_SUITE_CONFIGS["eval"], ONE_DEG): suite}
    if family == "sst":
        return {
            config_for_resolution(
                sst_config_filename(grid, level), ONE_DEG
            ): sst_to_1deg(configs[sst_config_filename(grid, level)])
            for grid in SST_GRIDS
            for level in SST_PERTURBATIONS
        }
    return {}


def is_1deg_config(filename: str) -> bool:
    return f"-{ONE_DEG}-" in filename


# --- paper kinds --------------------------------------------------------------------

# Ported from the 2026-06-26 generate_paper_configs.py; see its docstring for
# the kind naming and the experiments.
SOM_DATASET = (
    "/climate-default/"
    "2026-06-08-vertically-resolved-4deg-daily-c96-shield-som-ensemble-fme-dataset"
)
# Paper's 1xCO2 member (held out of every 2026-10-19 run, which train on
# ic_0001) and the 4xCO2 constant global-mean CO2 (volume mixing ratio).
SOM_CONTROL_FILE = "1xCO2-ic_0005.zarr"
SOM_4XCO2 = 0.0014537
SOM_ENSEMBLE_INITIAL_TIMES = [
    f"{year}-{month:02d}-02T00:00:00"
    for year in (2031, 2032, 2033)
    for month in range(1, 13)
]
ERA5_DATA_PATH = "/climate-default"
ERA5_FILE = "2026-04-17-era5-4deg-8layer-daily-1940-2025.zarr"
ERA5_ABRUPT_FIRST_TIME = "2015-01-01T00:00:00"
ERA5_ABRUPT_N_STEPS = 3652
ERA5_ENSEMBLE_INITIAL_TIMES = [
    f"{year}-{month:02d}-01T00:00:00"
    for year in (2015, 2016, 2017)
    for month in range(1, 13)
]
# Four times ERA5's global_mean_co2 on 2015-01-01.
ERA5_CO2_4X = 4 * 0.00039861797
ENSEMBLE_N_STEPS = 90
ENSEMBLE_FORWARD_STEPS_IN_MEMORY = 1
EVALUATOR_FORWARD_STEPS_IN_MEMORY = 40
ABRUPT_MONTHLY_NAMES = [
    "surface_temperature",
    "LHTFLsfc",
    "SHTFLsfc",
    "DLWRFsfc",
    "DSWRFsfc",
    "ULWRFsfc",
    "USWRFsfc",
    "ULWRFtoa",
    "USWRFtoa",
    "PRATEsfc",
    "total_frozen_precipitation_rate",
]
SLAB_OCEAN_OVERRIDE = {
    "ocean": {
        "surface_temperature_name": "surface_temperature",
        "ocean_fraction_name": "ocean_fraction",
        "interpolate": False,
        "slab": {
            "mixed_layer_depth_name": "prescribed_mixed_layer_depth",
            "q_flux_name": "prescribed_qflux",
        },
    }
}
SOM_LABEL = LABEL_RENAMES["som"]
ERA5_LABEL = "era5"


def _zarr_dataset(data_path: str, file_pattern: str, co2: float | None = None) -> dict:
    dataset: dict = {
        "data_path": data_path,
        "file_pattern": file_pattern,
        "engine": "zarr",
    }
    if co2 is not None:
        dataset["overwrite"] = {"constant": {"global_mean_co2": co2}}
    return dataset


def _evaluator_config(
    *,
    n_forward_steps: int,
    forward_steps_in_memory: int,
    loader_dataset: dict,
    start_times: list[str],
    data_writer: dict,
    label: str,
    aggregator: dict | None = None,
    slab: bool = False,
) -> dict:
    cfg: dict = {
        "experiment_dir": "/results",
        "n_forward_steps": n_forward_steps,
        "forward_steps_in_memory": forward_steps_in_memory,
        "checkpoint_path": MOUNTED_CHECKPOINT_PATH,
        "allow_incompatible_dataset": True,
        "labels": [label],
        "logging": _logging(),
        "loader": {
            "dataset": loader_dataset,
            "start_indices": {"times": list(start_times)},
            "num_data_workers": 8,
        },
        "data_writer": data_writer,
    }
    if aggregator is not None:
        cfg["aggregator"] = aggregator
    if slab:
        cfg["stepper_override"] = copy.deepcopy(SLAB_OCEAN_OVERRIDE)
    return cfg


def _ensemble_config(dataset: dict, times: list[str], label: str, slab: bool) -> dict:
    """Paper's 36-monthly-IC, 90-day ensemble evaluator: one config, one job."""
    return _evaluator_config(
        n_forward_steps=ENSEMBLE_N_STEPS,
        forward_steps_in_memory=ENSEMBLE_FORWARD_STEPS_IN_MEMORY,
        loader_dataset=dataset,
        start_times=times,
        data_writer=_no_files(),
        label=label,
        slab=slab,
    )


def _era5_10yr_config(co2: float | None) -> dict:
    return _evaluator_config(
        n_forward_steps=ERA5_ABRUPT_N_STEPS,
        forward_steps_in_memory=EVALUATOR_FORWARD_STEPS_IN_MEMORY,
        loader_dataset=_zarr_dataset(ERA5_DATA_PATH, ERA5_FILE, co2),
        start_times=[ERA5_ABRUPT_FIRST_TIME],
        data_writer={
            "save_prediction_files": False,
            "save_monthly_files": True,
            "names": list(ABRUPT_MONTHLY_NAMES),
        },
        label=ERA5_LABEL,
        aggregator={"log_zonal_mean_images": False},
    )


PAPER_KINDS: dict[str, tuple[str, Callable[[], dict]]] = {
    # kind -> (family, builder)
    "som-abrupt-4xCO2-ens-sstslab-eval": (
        "paper-som",
        lambda: _ensemble_config(
            _zarr_dataset(SOM_DATASET, SOM_CONTROL_FILE, SOM_4XCO2),
            SOM_ENSEMBLE_INITIAL_TIMES,
            SOM_LABEL,
            slab=True,
        ),
    ),
    "som-control-dataCO2-ens-sstslab-eval": (
        "paper-som",
        lambda: _ensemble_config(
            _zarr_dataset(SOM_DATASET, SOM_CONTROL_FILE),
            SOM_ENSEMBLE_INITIAL_TIMES,
            SOM_LABEL,
            slab=True,
        ),
    ),
    "era5-abrupt-4xCO2-10yr-sstprescribed-eval": (
        "paper-era5",
        lambda: _era5_10yr_config(ERA5_CO2_4X),
    ),
    "era5-control-dataCO2-10yr-sstprescribed-eval": (
        "paper-era5",
        lambda: _era5_10yr_config(None),
    ),
    "era5-abrupt-4xCO2-ens-sstprescribed-eval": (
        "paper-era5",
        lambda: _ensemble_config(
            _zarr_dataset(ERA5_DATA_PATH, ERA5_FILE, ERA5_CO2_4X),
            ERA5_ENSEMBLE_INITIAL_TIMES,
            ERA5_LABEL,
            slab=False,
        ),
    ),
    "era5-control-dataCO2-ens-sstprescribed-eval": (
        "paper-era5",
        lambda: _ensemble_config(
            _zarr_dataset(ERA5_DATA_PATH, ERA5_FILE),
            ERA5_ENSEMBLE_INITIAL_TIMES,
            ERA5_LABEL,
            slab=False,
        ),
    ),
}


def paper_config_filename(kind: str, *, c3: bool = False) -> str:
    suffix = "-v3-c3" if c3 and PAPER_KINDS[kind][0] == "paper-som" else ""
    return f"{PAPER_CONFIG_PREFIX}{kind}-config-4deg{suffix}.yaml"


# --- families -------------------------------------------------------------------------

FAMILIES = ("eval", "cm4xshield", "cm4-1pct", "sst", "paper-som", "paper-era5")


def family_configs(family: str) -> dict[str, dict]:
    """Filename -> config of one family, 4deg and (one_deg_configs) 1deg."""
    configs = _family_configs_4deg(family)
    return configs | one_deg_configs(family, configs)


def _family_configs_4deg(family: str) -> dict[str, dict]:
    if family == "eval":
        return {
            EVAL_SUITE_CONFIGS[family]: build_eval_suite(),
            # C3 retains the original source-specific conditioning labels.
            V3_C3_EVAL_CONFIG: build_eval_suite(
                {label: label for label in LABEL_RENAMES}
            ),
        }
    if family == "cm4xshield":
        return {
            eval_suite_config(family, variant): build_cm4_xshield_suite(variant)
            for variant in CM4_XSHIELD_VARIANTS
        }
    if family == "cm4-1pct":
        return {
            eval_suite_config(family, variant): build_cm4_1pct_suite(variant)
            for variant in CM4_XSHIELD_VARIANTS
        }
    if family == "sst":
        return {
            sst_config_filename(grid, level, c3=c3): build_sst_config(
                grid, level, c3=c3
            )
            for grid in SST_GRIDS
            for c3 in ((False, True) if grid == "c96" else (False,))
            for level in SST_PERTURBATIONS
        }
    if family in ("paper-som", "paper-era5"):
        configs = {
            paper_config_filename(kind): builder()
            for kind, (kind_family, builder) in PAPER_KINDS.items()
            if kind_family == family
        }
        if family == "paper-som":
            configs.update(
                {
                    paper_config_filename(kind, c3=True): configs[
                        paper_config_filename(kind)
                    ]
                    | {"labels": ["som"]}
                    for kind, (kind_family, _) in PAPER_KINDS.items()
                    if kind_family == family
                }
            )
        return configs
    raise ValueError(f"unknown family {family!r}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--family",
        nargs="+",
        choices=FAMILIES,
        default=list(FAMILIES),
        help="Families to (re)generate (default: all).",
    )
    parser.add_argument(
        "--out-dir",
        type=pathlib.Path,
        default=INFERENCE_CONFIGS_DIR,
        help="Directory to write to (default: inference_configs/).",
    )
    args = parser.parse_args()
    paths_by_variant: dict[str, list[pathlib.Path]] = {}
    missing = []
    for arch in ARCHS:
        for run in cm4_xshield_runs(arch):
            path = run_config_path(run)
            if not path.exists():
                # A listed run (EXPLICIT_RUNS) whose config is not written yet.
                missing.append(path.name)
                continue
            variant = _cm4_xshield_variant(arch, run)
            paths_by_variant.setdefault(variant, []).append(path)
    if missing:
        print(f"Not checked (no run config yet): {len(missing)} run(s)")
    for variant, paths in paths_by_variant.items():
        check_shared_sources(paths, variant)
    for family in args.family:
        for filename, cfg in family_configs(family).items():
            gantry_args: tuple[str, ...] = ()
            gpus = 1
            if is_1deg_config(filename):
                gantry_args = ONE_DEG_GANTRY_ARGS
                if "inferences" in cfg:
                    gpus = one_deg_gpus(cfg)
            _dump(cfg, args.out_dir / filename, _header(cfg, gantry_args, gpus))


if __name__ == "__main__":
    main()
