"""Generate the 1deg FM v3 run configs (wandb group ace2-fm-1deg-v3-2026-12-01).

9 runs, seeds 0, 1, 2 each: the two 4deg v3 run families of
create_fm_v3_jobs.py / create_fm_v3_grid_jobs.py ported to 1deg, and a wider
variant of the Swin one:
- ace-train-config-1deg-nc-sfno-v3-fm-e3sm-balanced-c2-cellloss-s{seed}-maskoff
- ace-train-config-1deg-nc-swin-v2.2-v3-fm-e3sm-temperature-c2-cellloss-s{seed}-maskon
- ace-train-config-1deg-nc-swin-v2.2-v3-e384-fm-e3sm-temperature-c2-cellloss-
  s{seed}-maskon

Each is the running 1deg v2 recipe, base_configs/ace-train-config-1deg-nc-
sfno-v2-fm-e3sm-balanced.yaml (data, label conditioning, batch, time buffer,
samples_per_epoch 11037, 120 epochs, n_forward_steps schedule, last-step-only
loss, EMA 0.999, h500 loss weight 5, validation and inline inference), with
only these changes (make_config asserts no other key path differs):
- seed.
- Normalization (both archs): the 4deg v3 c2-cellloss block
  (create_fm_v3_jobs.make_normalization(..., "c2", "cellloss", stats_dir)) on
  the 1deg per-cell stats in STATS_DIR: network = pooled per-cell
  centering.nc + scaling-full-field.nc (floor 0.01) plus grouped per-cell
  groups/{c96,era5,cm4,xshield,e3sm} (floor 0.01; groups/e3sm, not the
  parent's e3sm-filled), default_label era5 and the parent's pinned
  variables; loss = pooled per-cell full-field and residual = pooled per-cell
  residual scaling, both with floor 0.1.
- nc-sfno-v3: nothing else (the parent's NoiseConditionedSFNO embed_dim 1024,
  its 500-iteration linear LR warmup, balanced label weights 0.2 each, no
  input masking).
- nc-swin-v2.2-v3: the 4deg v3 Swin (create_fm_v3_grid_jobs.py) model,
  optimizer, mix and masking, with the model scaled to 1deg:
  - builder: the 4deg NoiseConditionedSwinTransformer block (patch_size
    [1, 1], embed_dim 256, num_heads [4, 8, 8, 4], window [4, 8]) with
    num_levels 4 and padding pad_lat [8, 4], pad_lon [12, 12] (180 x 360
    padded to 192 x 384 tokens, one per grid cell). The 4deg network's
    stages (4, 8, 16 degree tokens, bottleneck 12 x 24) are kept at the
    same physical scales, with 1 and 2 degree stages added: 77.0M params,
    about 0.17x the 1deg SFNO's FLOPs (0.24x at 4deg). An earlier version
    (patch [2, 2], num_levels 3, embed_dim 320, heads [5, 10, 10, 5],
    111.9M params) used 0.078x the SFNO's FLOPs and was replaced;
    `float32_matmul_precision: high`;
  - optimization: the 4deg Swin block (FusedAdam, weight decay 0.01, LR 1e-4,
    max_consecutive_non_finite_losses 5) with its 2-epoch staged warmup as
    per-iteration ConstantLR pieces of one epoch each at factors 0.01 and
    0.505, then constant factor 1.0 to the end (no cooldown, as the 1deg
    recipe has none); ITERATIONS_PER_EPOCH = 12420;
  - label_sampling weights: create_fm_v3_grid_jobs.temperature_weights
    (alpha 0.7) over the 1deg training timesteps per label (LABEL_TIMESTEPS);
  - `input_dropout: {default: {max_masked_vars: 10}}` in the step config.
- nc-swin-v2.2-v3-e384: nc-swin-v2.2-v3 with embed_dim 384 instead of 256
  (bottleneck 768), num_heads unchanged (head dim 96), nothing else changed:
  about 2.25x the Swin's FLOPs, near the 1deg SFNO's wall time. At matched
  optimizer steps the 256 Swin trails the SFNO by more at 1deg than at 4deg
  on every validation variable, and its 1deg memory (~54 GiB of 80) leaves
  room for 1.5x width but not 2x depth (no gradient checkpointing, no AMP).

The 1deg training timesteps per label are 4x the 4deg daily ones: the 1deg
stores are 6-hourly (verify_fm_1deg_data.py checks this on Beaker; it cannot
be checked here without weka). c96 and era5 are counted here from the subset
windows of the 1deg concat (the same windows as at 4deg); cm4, xshield and
e3sm are whole stores, assumed to hold the same simulated years as the 4deg
daily ones. Scaling every count by 4 leaves the temperature weights equal to
the 4deg ones (asserted).

The per-cell stats directory is STATS_DIR, the output of the 1deg stats job
(--stats-dir overrides it).

Usage:
    python create_fm_1deg_v3_jobs.py [--stats-dir DIR]
"""

import argparse
import copy
import math
import pathlib
from dataclasses import dataclass

import create_fm_v3_grid_jobs as grid
import create_fm_v3_jobs as v3
import yaml
from create_fm_1deg_jobs import (
    COMPILE_MODE,
    CONFIG_PREFIX,
    EXP_DIR,
    RUN_CONFIGS_DIR,
    SEEDS,
    dump,
)
from create_fm_1deg_jobs import parent_path as v2_1deg_parent_path
from create_fm_v2_followup_jobs import (
    BATCH_SIZE,
    PARENT_WARMUP_FACTORS,
    TIME_BUFFER,
    _piece,
)
from create_fm_v2_jobs import MAX_MASKED_VARS, SAMPLES_PER_EPOCH
from create_fm_v2_jobs import run_config_name as run_config_name_4deg
from submit_fm_jobs import config_to_job_name

# Output of the 1deg per-cell stats job (beaker 01M8QC4WRZJ0M3Q4YQKECKGSH0,
# scripts/data_process/configs/fm-1deg-v3-e3sm-balanced-percell-stats.yaml).
STATS_DIR: str | None = (
    "/climate-default/alexeyy/norm_ablation_0/2026-12-01-fm-1deg-v3-e3sm-balanced-percell"
)

WANDB_GROUP = "ace2-fm-1deg-v3-2026-12-01"
JOB_PREFIX = "ace2-fm-1deg-"
PARENT_ARM = "fm-e3sm-balanced"
PARENT = v2_1deg_parent_path(PARENT_ARM)
PARENT_STATS_DIR = (
    "/climate-default/alexeyy/norm_ablation_0/2026-11-13-fm-1deg-e3sm-balanced"
)

SFNO = grid.SFNO  # nc-sfno-v3
SWIN = grid.SWIN  # nc-swin-v2.2-v3
SWIN_E384 = f"{SWIN}-e384"
SWIN_ARCHS = (SWIN, SWIN_E384)
ARCHS = (SFNO, *SWIN_ARCHS)
MIXES = {SFNO: "balanced", SWIN: "temperature", SWIN_E384: "temperature"}
MASKS = {SFNO: False, SWIN: True, SWIN_E384: True}
NETWORK = "c2"
LOSS = "cellloss"

MAX_EPOCHS = 120
N_GPUS = 8  # submit_fm_1deg_jobs.N_GPUS
SAMPLES_PER_EPOCH_1DEG = 11037


def iterations_per_epoch(
    samples_per_epoch: int, n_gpus: int, batch_size: int, time_buffer: int
) -> int:
    """create_fm_v3_jobs.iterations_per_epoch for any GPU count: each rank
    takes ceil(samples / n_gpus) time_buffer windows of time_buffer + 1
    batches of batch_size / n_gpus.
    """
    windows_per_rank = math.ceil(samples_per_epoch / n_gpus)
    batches = windows_per_rank * (time_buffer + 1)
    per_rank_batch = batch_size // n_gpus
    assert batches % per_rank_batch == 0
    return batches // per_rank_batch


assert iterations_per_epoch(
    SAMPLES_PER_EPOCH, v3.N_GPUS, BATCH_SIZE, TIME_BUFFER
) == v3.iterations_per_epoch(SAMPLES_PER_EPOCH)
# create_fm_1deg_jobs.py: "12420 in the real runs".
ITERATIONS_PER_EPOCH = iterations_per_epoch(
    SAMPLES_PER_EPOCH_1DEG, N_GPUS, BATCH_SIZE, TIME_BUFFER
)
assert ITERATIONS_PER_EPOCH == 12420

# The 4deg Swin v3 builder at 1deg: one token per grid cell as at 4deg, two
# more levels so the 4deg stages keep their physical scales; 180 x 360
# padded to 192 x 384 (a multiple of window x 2**num_levels).
SWIN_PADDING = {
    "activate": True,
    "mode": "earth",
    "pad_lat": [8, 4],
    "pad_lon": [12, 12],
}
SWIN_BUILDER_CHANGES: dict[str, object] = {
    "patch_size": [1, 1],
    "num_levels": 4,
    "embed_dim": 256,
    "num_heads": [4, 8, 8, 4],
    "padding_conf": SWIN_PADDING,
}
SWIN_EMBED_DIMS = {SWIN: 256, SWIN_E384: 384}

# 6-hourly timesteps per 4deg daily one (see the module docstring).
STEPS_PER_DAY = 4
WHOLE_STORE_LABELS = ("cm4", "xshield", "e3sm")


@dataclass(frozen=True)
class Run:
    arch: str
    seed: int

    @property
    def stem(self) -> str:
        mask = "maskon" if MASKS[self.arch] else "maskoff"
        return (
            f"{self.arch}-fm-e3sm-{MIXES[self.arch]}-{NETWORK}-{LOSS}-"
            f"s{self.seed}-{mask}"
        )

    @property
    def config_name(self) -> str:
        return f"{CONFIG_PREFIX}{self.stem}.yaml"

    @property
    def job_name(self) -> str:
        return f"{JOB_PREFIX}{self.stem}"

    @property
    def path(self) -> pathlib.Path:
        return RUN_CONFIGS_DIR / self.config_name


def runs(archs: tuple[str, ...] = ARCHS, seeds: tuple[int, ...] = SEEDS) -> list[Run]:
    return [Run(arch, seed) for arch in archs for seed in seeds]


for _run in runs():
    assert config_to_job_name(_run.config_name) == _run.job_name, _run


# --- normalization ---------------------------------------------------------------


def check_parent_normalization(normalization: dict) -> None:
    """The 1deg parent's normalization: the scalar PARENT_STATS_DIR stats,
    the default loss, grouped by GROUP_LABELS with the default label era5.
    """
    assert normalization["network"] == v3._stats(PARENT_STATS_DIR, "scaling-full-field")
    assert normalization["residual"] == v3._stats(PARENT_STATS_DIR, "scaling-residual")
    assert "loss" not in normalization
    grouped = normalization["grouped"]
    assert list(grouped["groups"]) == list(v3.GROUP_LABELS)
    for label, group in grouped["groups"].items():
        root = f"{PARENT_STATS_DIR}/groups/{v3.PARENT_GROUP_DIRS[label]}"
        assert group == v3._stats(root, "scaling-full-field"), label
    assert grouped["default_label"] == v3.DEFAULT_LABEL


def make_normalization(parent_normalization: dict, stats_dir: str) -> dict:
    """The 4deg v3 c2-cellloss normalization on `stats_dir`.

    create_fm_v3_jobs.make_normalization checks its argument is the 4deg v2
    block; its output depends on that block only through the grouped
    pinned_variables, which the 1deg parent shares, so it is called with the
    4deg v2 parent's block.
    """
    check_parent_normalization(parent_normalization)
    parent_4deg = yaml.safe_load(v3.Run(NETWORK, LOSS, 0).parent_config.read_text())
    normalization_4deg = parent_4deg["stepper"]["step"]["config"]["normalization"]
    assert (
        normalization_4deg["grouped"]["pinned_variables"]
        == parent_normalization["grouped"]["pinned_variables"]
    )
    return v3.make_normalization(normalization_4deg, NETWORK, LOSS, stats_dir)


# --- Swin ------------------------------------------------------------------------


def swin_reference_4deg(seed: int) -> dict:
    """The 4deg create_fm_v3_grid_jobs.py Swin config this run ports."""
    name = run_config_name_4deg(
        SWIN, f"fm-e3sm-temperature-{NETWORK}-{LOSS}", seed, True
    )
    return yaml.safe_load((RUN_CONFIGS_DIR / name).read_text())


def swin_builder(reference: dict, arch: str) -> dict:
    builder = copy.deepcopy(reference["stepper"]["step"]["config"]["builder"])
    assert builder["type"] == "NoiseConditionedSwinTransformer"
    config = builder["config"]
    assert config["embed_dim"] == grid.SWIN_EMBED_DIM
    assert set(SWIN_BUILDER_CHANGES) <= set(config)
    assert config["padding_conf"].keys() == SWIN_PADDING.keys()
    config.update(copy.deepcopy(SWIN_BUILDER_CHANGES))
    config["embed_dim"] = SWIN_EMBED_DIMS[arch]
    return builder


def swin_scheduler() -> dict:
    """The 4deg Swin warmup (one ConstantLR piece per epoch at
    PARENT_WARMUP_FACTORS), then constant factor 1.0 to the end.
    """
    pieces = [
        (
            _piece("ConstantLR", factor=factor, total_iters=ITERATIONS_PER_EPOCH),
            ITERATIONS_PER_EPOCH,
        )
        for factor in PARENT_WARMUP_FACTORS
    ]
    n_constant = (MAX_EPOCHS - len(pieces)) * ITERATIONS_PER_EPOCH
    pieces.append(
        (_piece("ConstantLR", factor=1.0, total_iters=n_constant), n_constant)
    )
    milestones: list[int] = []
    for _, n in pieces[:-1]:
        milestones.append((milestones[-1] if milestones else 0) + n)
    return {"schedulers": [p for p, _ in pieces], "milestones": milestones}


def swin_optimization(reference: dict, parent_optimization: dict) -> dict:
    optimization = copy.deepcopy(reference["optimization"])
    assert optimization["max_consecutive_non_finite_losses"] == 5
    # The warmup pieces are the 4deg ones up to the epoch length.
    for piece_4deg, factor in zip(
        optimization["scheduler"]["schedulers"], PARENT_WARMUP_FACTORS
    ):
        assert piece_4deg["kwargs"]["factor"] == factor
    for key, value in parent_optimization.items():
        if key != "scheduler":
            assert optimization[key] == value, key
    optimization["scheduler"] = swin_scheduler()
    return optimization


def _inclusive_timesteps(concat: list[dict], label: str) -> int:
    days = [
        v3._inclusive_days(dataset["subset"])
        for dataset in concat
        if dataset["labels"] == [label]
    ]
    return STEPS_PER_DAY * sum(days)


def label_timesteps(concat: list[dict]) -> dict[str, int]:
    """1deg training timesteps per label (see the module docstring)."""
    timesteps = {}
    for label, n_4deg in grid.LABEL_TIMESTEPS.items():
        if label in WHOLE_STORE_LABELS:
            assert all(
                "subset" not in d for d in concat if d["labels"] == [label]
            ), label
            timesteps[label] = STEPS_PER_DAY * n_4deg
        else:
            timesteps[label] = _inclusive_timesteps(concat, label)
            assert timesteps[label] == STEPS_PER_DAY * n_4deg, label
    return timesteps


def temperature_weights(concat: list[dict]) -> dict[str, float]:
    weights = grid.temperature_weights(label_timesteps(concat))
    assert weights == grid.temperature_weights()
    return weights


# --- configs ---------------------------------------------------------------------


def _diff_paths(a, b, prefix: str = "") -> set[str]:
    """Dotted key paths where `a` and `b` differ (lists compared whole)."""
    if isinstance(a, dict) and isinstance(b, dict):
        paths = set()
        for key in a.keys() | b.keys():
            path = f"{prefix}{key}"
            if key not in a or key not in b:
                paths.add(path)
            else:
                paths |= _diff_paths(a[key], b[key], f"{path}.")
        return paths
    return set() if a == b else {prefix.removesuffix(".")}


STEP = "stepper.step.config"
ALLOWED_DIFFS = {
    SFNO: ("seed", f"{STEP}.normalization"),
    SWIN: (
        "seed",
        f"{STEP}.normalization",
        f"{STEP}.builder",
        f"{STEP}.float32_matmul_precision",
        f"{STEP}.input_dropout",
        "optimization.scheduler",
        "optimization.max_consecutive_non_finite_losses",
        "train_loader.label_sampling.weights",
    ),
}
ALLOWED_DIFFS[SWIN_E384] = ALLOWED_DIFFS[SWIN]


def check_diff(parent: dict, cfg: dict, arch: str) -> set[str]:
    paths = _diff_paths(parent, cfg)
    allowed = ALLOWED_DIFFS[arch]
    unexpected = {
        p for p in paths if not any(p == a or p.startswith(f"{a}.") for a in allowed)
    }
    assert not unexpected, sorted(unexpected)
    return paths


def make_config(run: Run, stats_dir: str) -> dict:
    parent = yaml.safe_load(PARENT.read_text())
    assert parent["seed"] == 0
    assert parent["max_epochs"] == MAX_EPOCHS
    loader = parent["train_loader"]
    assert loader["batch_size"] == BATCH_SIZE
    assert loader["time_buffer"] == TIME_BUFFER
    assert loader["label_sampling"]["samples_per_epoch"] == SAMPLES_PER_EPOCH_1DEG
    assert loader["label_sampling"]["weights"] == {
        label: 0.2 for label in v3.GROUP_LABELS
    }
    cfg = copy.deepcopy(parent)
    cfg["seed"] = run.seed
    step = cfg["stepper"]["step"]["config"]
    assert "input_dropout" not in step
    step["normalization"] = make_normalization(step["normalization"], stats_dir)
    if run.arch in SWIN_ARCHS:
        reference = swin_reference_4deg(run.seed)
        # Key order as in the 4deg Swin step config.
        step_keys = list(step)
        step_keys.insert(step_keys.index("builder"), "float32_matmul_precision")
        step["builder"] = swin_builder(reference, run.arch)
        step["float32_matmul_precision"] = "high"
        step["input_dropout"] = {"default": {"max_masked_vars": MAX_MASKED_VARS}}
        assert (
            step["input_dropout"]
            == reference["stepper"]["step"]["config"]["input_dropout"]
        )
        cfg["stepper"]["step"]["config"] = {
            key: step[key] for key in step_keys + ["input_dropout"]
        }
        cfg["optimization"] = swin_optimization(reference, parent["optimization"])
        cfg["train_loader"]["label_sampling"]["weights"] = temperature_weights(
            loader["dataset"]["concat"]
        )
    check_diff(parent, cfg, run.arch)
    return cfg


def header(run: Run) -> str:
    changes = "seed, normalization (v3 c2-cellloss)"
    if run.arch in SWIN_ARCHS:
        model = "1deg Swin" if run.arch == SWIN else "1deg Swin, embed_dim 384"
        changes += (
            f", model ({model}), optimization (Swin warmup), temperature label"
            " weights, input masking"
        )
    lines = [
        "# Generated by create_fm_1deg_v3_jobs.py; do not edit by hand.",
        f"# Parent: base_configs/{PARENT.name}",
        f"# Differs from the parent only in: {changes}; see create_fm_1deg_v3_jobs.py.",
        "# Compiled without CUDA graphs: at 1deg their memory pools (54 GiB of an",
        "# 80 GiB H100 after one epoch) left no room for validation, and the kernels",
        "# are too large for the launch overhead CUDA graphs save to matter.",
        f"# arg: --env FME_COMPILE_MODE={COMPILE_MODE}",
    ]
    if run.arch in SWIN_ARCHS:
        lines += [
            "# Triton 3.6.0's LLVM Loop Strength Reduction aborts ('Value is not",
            "# SCEVable!', llvm/llvm-project#114029, fixed upstream by #214902) on",
            "# one backward kernel of the 1deg Swin (layer-norm + PatchMerging",
            "# slice + DropPath backward, seen at patch 2 / embed_dim 320 and",
            "# kept for the patch 1 / embed_dim 256 model); disable only LSR.",
            "# Debugged on branch debug/swin-1deg-triton-scev.",
            "# arg: --env DISABLE_LLVM_OPT=disable-lsr",
        ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--stats-dir",
        default=STATS_DIR,
        required=STATS_DIR is None,
        help="1deg per-cell stats directory (default: STATS_DIR, once set).",
    )
    parser.add_argument(
        "--out-dir",
        type=pathlib.Path,
        default=RUN_CONFIGS_DIR,
        help="Directory to write the configs to (default: run_configs/).",
    )
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for run in runs():
        path = args.out_dir / run.config_name
        path.write_text(header(run) + dump(make_config(run, args.stats_dir)))
        shown = path.relative_to(EXP_DIR) if path.is_relative_to(EXP_DIR) else path
        print(f"Wrote {shown}")


if __name__ == "__main__":
    main()
