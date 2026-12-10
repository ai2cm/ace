# SPDX-FileCopyrightText: Copyright (c) 2026 Allen Institute for AI
# SPDX-License-Identifier: Apache-2.0
r"""
Entry point for ACE downscaling distillation via FastGen.

Usage::

    python -m fme.downscaling.distillation.fastgen_train \\
        --config fme/downscaling/distillation/configs/sft_spike.py \\
        --teacher-checkpoint /path/to/teacher.ckpt \\
        --data-yaml /path/to/coarse-only.yaml \\
        [- model.net_optimizer.lr=2e-5 ...]

The ``-`` separator before FastGen key=value overrides is required by
FastGen's ``override_config_with_opts`` (mirrors its own CLI convention).

The data YAML only needs a coarse dataset — fine ground-truth data is not
required.  The teacher's EDM sampler generates x0 targets at training time.
Minimal example::

    train_data:
      coarse:
        - data_path: /path/to/coarse.zarr
          file_pattern: "*.nc"
          engine: zarr
      batch_size: 1
      num_data_workers: 4
      strict_ensemble: false

Environment variables:
    ACE_TEACHER_CKPT  — fallback when ``--teacher-checkpoint`` is not set.
    FASTGEN_OUTPUT_ROOT — where FastGen writes logs/checkpoints. Defaults to
        $AGENT_OUTPUT_DIR when that is set (agent-VM gantry jobs), else
        FastGen's own default.
"""

from __future__ import annotations

import argparse
import copy
import importlib
import multiprocessing
import os
import warnings
from typing import TYPE_CHECKING, Any

import dacite
import torch
import yaml

from fme.core.distributed.distributed import Distributed
from fme.downscaling.data.config import DataLoaderConfig
from fme.downscaling.data.datasets import GriddedData
from fme.downscaling.distillation.best_student_callback import (
    BestStudentCheckpointCallback,
)
from fme.downscaling.distillation.discriminator_taps import (
    discriminator_edm_kwargs,
    parse_feature_resolutions,
)
from fme.downscaling.distillation.fastgen_loader import AceConditionBuilder
from fme.downscaling.distillation.fastgen_teacher import AceDiffusionTeacher
from fme.downscaling.models import CheckpointModelConfig

# FastGen imports are deferred to main() so that `--help` and import-time
# checks work without a fully-installed FastGen environment.
if TYPE_CHECKING:
    from fastgen.configs.config import BaseConfig


# Must be module-level for pickling under DDP / checkpointing.
def _copy_ace_teacher(
    teacher: AceDiffusionTeacher, student_grid_cfg: Any = None
) -> AceDiffusionTeacher:
    """Return an independent deepcopy of *teacher*.

    Used as a ``LazyCall`` target so each ``instantiate(config.model.net)``
    call in FastGen (for student, teacher-copy, EMA, ...) returns a distinct
    ``AceDiffusionTeacher`` with no shared weight tensors.

    FastGen v0.2.0 builds the student (and EMA) networks with
    ``instantiate(config.net, student_grid_cfg=config.student_grid_cfg)``; the
    grid sets the student's sampling steps/times, so it is attached to the
    copy's noise schedule (otherwise it would keep the 1-step default).
    """
    result = copy.deepcopy(teacher)
    if student_grid_cfg is not None:
        result.noise_scheduler.student_grid_cfg = student_grid_cfg
    return result


def _set_teacher_as_net(config: BaseConfig, teacher: AceDiffusionTeacher) -> None:
    """Point FastGen's ``config.model.net`` at deepcopies of *teacher*.

    FastGen calls ``instantiate(config.model.net)`` for the student, the
    frozen teacher copy and any EMA network; each gets its own deepcopy, so
    freezing the teacher copy never affects the student.  Weights come from
    the copy, so no pretrained checkpoint path is set (FastGen v0.2.0 tries to
    load any non-``None`` path, including ``""``).
    """
    from fastgen.configs.instantiate import LazyCall as L

    config.model.net = L(_copy_ace_teacher)(teacher=teacher)
    config.model.pretrained_model_path = None
    config.model.use_ema = []


def _set_cuda_backend(config: BaseConfig) -> None:
    """Apply the trainer's cuDNN / TF32 settings, as upstream ``setup`` does."""
    from fastgen.utils.scripts import set_cuda_backend

    set_cuda_backend(
        config.trainer.cudnn.deterministic,
        config.trainer.cudnn.benchmark,
        config.trainer.tf32_matmul,
        config.trainer.tf32_conv,
        config.trainer.fp16_reduced_precision_reduction,
        torch_compile_enabled=config.model.torch_compile_mode is not None,
    )
    _sync_legacy_tf32_matmul(config.trainer.tf32_matmul)
    _check_tf32_matmul_consistent()


def _sync_legacy_tf32_matmul(tf32_matmul: bool) -> None:
    """Set torch's legacy TF32 matmul flag to match the new-API setting.

    Without torch.compile, ``set_cuda_backend`` sets only the new API
    (``matmul.fp32_precision``).  The legacy flag starts from
    ``TORCH_ALLOW_TF32_CUBLAS_OVERRIDE`` (``docker/Dockerfile`` sets it to 1),
    and when the two disagree torch raises on every read of the flag, which
    cuBLAS does on fp32 matmuls.  The legacy setter updates both, so every
    combination of the env var and ``trainer.tf32_matmul`` stays consistent.
    """
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r"Please use the new API settings to control TF32 behavior.*",
            category=UserWarning,
        )
        torch.backends.cuda.matmul.allow_tf32 = tf32_matmul


def _check_tf32_matmul_consistent() -> None:
    """Fail at startup, not mid-run, if torch's TF32 matmul settings conflict.

    Reading the legacy flag raises when the legacy and new APIs disagree
    (see ``_sync_legacy_tf32_matmul``).
    """
    try:
        torch.backends.cuda.matmul.allow_tf32
    except RuntimeError as exc:
        raise RuntimeError(
            "TF32 matmul settings conflict between torch's legacy and new APIs "
            "(TORCH_ALLOW_TF32_CUBLAS_OVERRIDE="
            f"{os.environ.get('TORCH_ALLOW_TF32_CUBLAS_OVERRIDE')!r}). Set the "
            "env var to match trainer.tf32_matmul (1 for True, 0 for False)."
        ) from exc


def _instantiate_fastgen_model(config: BaseConfig) -> Any:
    """Build the FastGen method model from ``config.model_class``.

    ``config.model`` is passed as a keyword (as upstream ``train.py`` does)
    rather than assigned into the LazyCall: assignment converts the attrs
    ``ModelConfig`` to a ``DictConfig``, which v0.2.0 methods cannot read.
    """
    from fastgen.configs.instantiate import instantiate

    return instantiate(config.model_class, config=config.model)


def _unwrap_denoiser(module: torch.nn.Module) -> torch.nn.Module:
    """Unwrap DDP / DummyWrapper to reach the bare UNetDiffusionModule.

    ``DiffusionModel.module`` is ``dist.wrap_module(...)`` — a ``DDP`` (under
    torchrun) or ``DummyWrapper`` (non-distributed) around the denoiser whose
    forward is ``(x, condition, sigma) -> x0``.  Mirrors the unwrap in
    ``AceDiffusionTeacher.__init__``.
    """
    from torch.nn.parallel import DistributedDataParallel as DDP

    from fme.core.distributed.non_distributed import DummyWrapper

    raw = module.module if isinstance(module, DDP) else module
    if isinstance(raw, DummyWrapper):
        raw = raw.module
    return raw


def _channels_to_panels(
    tensor: torch.Tensor, channel_names: list[str]
) -> tuple[torch.Tensor, str]:
    """Render each sample of a ``[B, C, H, W]`` batch as a row of channel panels.

    Each output channel (variable) becomes its own grayscale panel, min-max
    normalized to ``[0, 1]`` per channel over the whole batch so disparate
    fields (e.g. PRMSL vs precip) are each visible and samples are comparable.
    Returns a ``[B, 3, Hp, Wp]`` tensor in ``[0, 1]`` (one image per sample,
    grayscale replicated to RGB, channels laid out left to right) and a caption
    naming the columns.
    """
    import torchvision

    b, c, h, w = tensor.shape
    panels = tensor.detach().float().cpu()
    flat = panels.permute(1, 0, 2, 3).reshape(c, -1)
    lo = flat.min(dim=1).values.view(1, c, 1, 1)
    hi = flat.max(dim=1).values.view(1, c, 1, 1)
    panels = ((panels - lo) / (hi - lo).clamp(min=1e-8)).clamp(0.0, 1.0)
    rows = [
        torchvision.utils.make_grid(
            panels[i].unsqueeze(1).expand(c, 3, h, w), nrow=c, pad_value=1.0
        )
        for i in range(b)
    ]
    names = (
        list(channel_names) if len(channel_names) == c else [f"ch{i}" for i in range(c)]
    )
    caption = "cols: " + " | ".join(names)
    return torch.stack(rows), caption


# Marks a patched ``WandbCallback._save_batch`` and holds the unpatched one.
_ACE_ORIG_SAVE_BATCH_ATTR = "_ace_orig_save_batch"


def _install_wandb_media_patch(channel_names: list[str]) -> None:
    """Make FastGen's W&B sample media render non-RGB ACE outputs.

    FastGen v0.2.0 writes sample media in ``WandbCallback._save_batch``, which
    hands the tensor to ``save_media`` (PIL) and later logs the PNGs with
    ``wandb.Image``.  PIL cannot encode ``C`` other than 1/3/4 channels and
    would treat ``C == 4`` as RGBA, so 4D image tensors with ``C != 3`` are
    replaced by per-channel panels (see ``_channels_to_panels``) and their
    W&B captions name the columns.  RGB tensors, videos, audio and latents
    that a VAE will decode are passed through unchanged.

    ``channel_names`` is read at call time, so the caller may fill the list
    later.  Installing twice replaces the previous patch rather than stacking.
    """
    from fastgen.callbacks.wandb import WandbCallback

    orig = getattr(
        WandbCallback._save_batch,
        _ACE_ORIG_SAVE_BATCH_ATTR,
        WandbCallback._save_batch,
    )

    def _ace_save_batch(
        self,
        save_dir,
        kind,
        tensor,
        rank,
        prompts,
        vae,
        precision_amp_enc,
        model_media_kwargs,
    ):
        if (
            vae is None
            and isinstance(tensor, torch.Tensor)
            and tensor.ndim == 4
            and tensor.shape[0] > 0
            and tensor.shape[1] != 3
        ):
            panels, caption = _channels_to_panels(tensor, channel_names)
            # save_media expects FastGen's [-1, 1] pixel range.
            entries = orig(
                self,
                save_dir,
                kind,
                panels.mul(2.0).sub(1.0),
                rank,
                prompts,
                vae,
                precision_amp_enc,
                model_media_kwargs,
            )
            return [e if e.prompt else e._replace(prompt=caption) for e in entries]
        return orig(
            self,
            save_dir,
            kind,
            tensor,
            rank,
            prompts,
            vae,
            precision_amp_enc,
            model_media_kwargs,
        )

    setattr(_ace_save_batch, _ACE_ORIG_SAVE_BATCH_ATTR, orig)
    WandbCallback._save_batch = _ace_save_batch


class _CheckpointPruner:
    """Deletes old checkpoints after each save, keeping only the most recent N.

    Injected directly into ``Trainer.callbacks._callbacks`` after trainer init
    so it doesn't need a FastGen ``_target_`` DictConfig entry.

    Only rank-0 performs deletions; other ranks skip silently.

    Args:
        save_dir: Local directory where FastGen writes ``{iter:07d}.pth`` files.
        max_to_keep: Number of most-recent checkpoints to retain.
    """

    def __init__(self, save_dir: str, max_to_keep: int) -> None:
        self._save_dir = save_dir
        self._max_to_keep = max_to_keep

    # Satisfy FastGen's ``assert isinstance(_callback, Callback)`` check — we
    # implement only the one hook we need rather than inheriting the full class.
    def on_save_checkpoint_success(
        self, model=None, iteration: int = 0, path: str = ""
    ) -> None:
        try:
            from fastgen.utils.distributed import is_rank0
        except ImportError:
            return
        if not is_rank0():
            return
        try:
            names = [f for f in os.listdir(self._save_dir) if f.endswith(".pth")]
        except FileNotFoundError:
            return
        iterations = []
        for name in names:
            try:
                iterations.append(int(name.split(".")[0]))
            except ValueError:
                pass
        iterations.sort()
        to_delete = iterations[: max(0, len(iterations) - self._max_to_keep)]
        for it in to_delete:
            target = os.path.join(self._save_dir, f"{it:07d}.pth")
            try:
                os.remove(target)
            except OSError:
                pass

    # No-op stubs for all other FastGen callback hooks.
    def __getattr__(self, name: str):
        return lambda *args, **kwargs: None


class _EarlyStopAutoResume:
    """FastGen ``AutoResumeInterface`` that terminates on metric-based early stop.

    FastGen's ``Trainer`` polls ``auto_resume.termination_requested()`` once per
    iteration; when it returns True the trainer runs its clean-shutdown callbacks
    and returns, and it handles the DDP rank-0 → all-ranks broadcast itself. We
    reuse that designed extension point so early stopping needs no changes to the
    unmodified FastGen clone (see ARCHITECTURE.md).

    Duck-typed rather than subclassing ``AutoResumeInterface`` so this module needs
    no FastGen import; ``main`` assigns it to ``Trainer.auto_resume`` after
    construction and the trainer never isinstance-checks it. ``init`` /
    ``get_resume_details`` / ``request_resume`` are no-ops, so a termination is
    a clean stop, not a requeue.
    """

    def __init__(self, callback: BestStudentCheckpointCallback) -> None:
        self._callback = callback

    def init(self) -> None:
        return None

    def get_resume_details(self):
        return None

    def termination_requested(self) -> bool:
        return bool(self._callback.should_stop())

    def request_resume(self, user_dict) -> None:
        return None


class AceInfiniteDataLoader:
    """Infinite iterator wrapping ACE's ``GriddedData`` for FastGen.

    FastGen's ``Trainer`` reads ``.batch_size`` and ``.sampler_start_idx``
    directly from ``config.dataloader_train``, then calls
    ``instantiate(config.dataloader_train)`` which returns this object
    unchanged (FastGen's ``instantiate`` passes through non-DictConfig objects
    as-is), and finally iterates it via ``iter()`` / ``next()``.

    Args:
        data: Built ``GriddedData`` from ``DataLoaderConfig.build()``.
        condition_builder: ``AceConditionBuilder`` wrapping the teacher model.
        batch_size: Per-GPU batch size (mirrors the ACE data config value).
        patch_extent_yx: Optional ``(lat_tiles, lon_tiles)`` in *coarse* grid
            units for patch-based training.  ``None`` uses full-domain batches.
        shuffle: If True, shuffle patches within each time step. Only
            meaningful when patch_extent_yx is set.
        random_offset: If True, apply a random spatial offset each epoch so
            patch boundaries vary. Only meaningful when patch_extent_yx is set.
    """

    def __init__(
        self,
        data: GriddedData,
        condition_builder: AceConditionBuilder,
        batch_size: int,
        patch_extent_yx: tuple[int, int] | None = None,
        shuffle: bool = False,
        random_offset: bool = False,
    ) -> None:
        self.batch_size = batch_size
        # Trainer may set this for sampler resumption; we accept but ignore it
        # since ACE's data generator is stateless w.r.t. iteration count.
        self.sampler_start_idx: int | None = None
        self._data = data
        self._builder = condition_builder
        self._patch_extent_yx = patch_extent_yx
        self._shuffle = shuffle
        self._random_offset = random_offset

    def __iter__(self):
        while True:
            yield from self._builder.iter_fastgen_batches(
                self._data,
                patch_extent_yx=self._patch_extent_yx,
                shuffle=self._shuffle,
                random_offset=self._random_offset,
            )


def _load_data_config(yaml_path: str) -> DataLoaderConfig:
    """Parse a coarse-only data YAML into a ``DataLoaderConfig``.

    Accepts both a bare ``DataLoaderConfig`` dict and the standard training
    YAML format that nests the data config under a ``train_data:`` key.
    """
    with open(yaml_path) as f:
        raw = yaml.safe_load(f)
    data_dict = raw.get("train_data", raw)
    # strict=True is required so that XarrayDataConfig.subset resolves to
    # TimeSlice instead of silently falling back to an empty Slice (which
    # would load the entire underlying zarr regardless of start_time/stop_time).
    return dacite.from_dict(
        data_class=DataLoaderConfig,
        data=data_dict,
        config=dacite.Config(strict=True),
    )


def _positive_int(value: str) -> int:
    """Argparse type for counts that must be at least 1."""
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, got {value!r}")
    return number


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="ACE downscaling distillation via FastGen.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--config",
        required=True,
        metavar="SPIKE.py",
        help="Path to the FastGen spike config Python file.",
    )
    parser.add_argument(
        "--teacher-checkpoint",
        default=os.environ.get("ACE_TEACHER_CKPT", ""),
        metavar="CKPT",
        help="Path to the pre-trained ACE teacher checkpoint (.ckpt). "
        "Defaults to $ACE_TEACHER_CKPT.",
    )
    parser.add_argument(
        "--teacher-fine-coords",
        default=os.environ.get("ACE_TEACHER_FINE_COORDS") or None,
        metavar="ZARR",
        dest="teacher_fine_coords",
        help="Fine-grid coordinates zarr for a --teacher-checkpoint that does "
        "not store its fine coordinates (older checkpoints). Leave unset for "
        "checkpoints that store them; setting both is an error. Defaults to "
        "$ACE_TEACHER_FINE_COORDS.",
    )
    parser.add_argument(
        "--teacher-moe-checkpoint",
        default=os.environ.get("ACE_TEACHER_MOE_CKPT", ""),
        metavar="CKPT",
        dest="teacher_moe_checkpoint",
        help="Path to a bundled DenoisingMoEPredictor checkpoint (.ckpt) "
        "produced by DenoisingMoEPredictor.save(). When set, this takes "
        "precedence over --teacher-checkpoint. Defaults to "
        "$ACE_TEACHER_MOE_CKPT.",
    )
    parser.add_argument(
        "--expert-index",
        type=int,
        default=(
            int(os.environ["ACE_EXPERT_INDEX"])
            if os.environ.get("ACE_EXPERT_INDEX", "") != ""
            else None
        ),
        dest="expert_index",
        metavar="I",
        help=(
            "Distil a single expert (by ascending-sigma index) of an MoE "
            "teacher in-domain over its own sigma range, with no dispatch. "
            "Per-expert distillation: 0 = low-noise (Student-Lo), 1 = "
            "high-noise (Student-Hi). Only valid with --teacher-moe-checkpoint. "
            "Defaults to $ACE_EXPERT_INDEX (full dispatch when unset)."
        ),
    )
    parser.add_argument(
        "--val-mode",
        default=os.environ.get("ACE_VAL_MODE", "from_noise"),
        dest="val_mode",
        choices=["from_noise", "lo_renoise", "hi_cascade"],
        help=(
            "How BestStudentCheckpointCallback produces the student ensemble "
            "for validation. 'from_noise' (default) denoises fresh noise to a "
            "clean x0 (full-range student); 'lo_renoise' re-noises the teacher "
            "target to the student's sigma_max and denoises from there "
            "(per-expert Student-Lo); 'hi_cascade' validates a high-noise "
            "segment student end-to-end through a frozen Lo student "
            "(per-expert Student-Hi, requires --frozen-lo-checkpoint). "
            "Defaults to $ACE_VAL_MODE."
        ),
    )
    parser.add_argument(
        "--frozen-lo-checkpoint",
        default=os.environ.get("ACE_FROZEN_LO_CKPT", ""),
        dest="frozen_lo_checkpoint",
        metavar="CKPT",
        help=(
            "Path to a frozen low-noise segment student checkpoint (a "
            "DiffusionModel .ckpt written by save_student_checkpoint) to "
            "cascade through in --val-mode hi_cascade. Defaults to "
            "$ACE_FROZEN_LO_CKPT."
        ),
    )
    parser.add_argument(
        "--frozen-lo-steps",
        type=int,
        default=int(os.environ.get("ACE_FROZEN_LO_STEPS", "2")),
        dest="frozen_lo_steps",
        metavar="N",
        help=(
            "FastGen step count for the frozen Lo segment of the hi_cascade "
            "cascade (default 2). Defaults to $ACE_FROZEN_LO_STEPS."
        ),
    )
    parser.add_argument(
        "--frozen-lo-sigma-min",
        type=float,
        default=float(os.environ.get("ACE_FROZEN_LO_SIGMA_MIN", "0.005")),
        dest="frozen_lo_sigma_min",
        metavar="SIGMA",
        help=(
            "Lower sigma bound of the frozen Lo segment for hi_cascade "
            "(default 0.005). The segment boundary is taken from the trained "
            "Hi student's sigma_min, not this. Defaults to "
            "$ACE_FROZEN_LO_SIGMA_MIN."
        ),
    )
    parser.add_argument(
        "--disc-feature-depth",
        type=int,
        default=(
            int(os.environ["ACE_DISC_FEATURE_DEPTH"])
            if os.environ.get("ACE_DISC_FEATURE_DEPTH", "") != ""
            else None
        ),
        dest="disc_feature_depth",
        metavar="K",
        help=(
            "Offset (toward finer resolution) of the UNet encoder level the GAN "
            "discriminator taps, measured from the deepest/bottleneck level. "
            "0 (default) = bottleneck (coarsest, the historical pure-coarse "
            "critic); 1 = one level up, etc. Shifts which spectral band the "
            "adversarial gradient polices (deep=coarse, shallow=fine). The "
            "tapped level's channel count sets the discriminator in_channels "
            "automatically. Mutually exclusive with --disc-feature-res. "
            "Defaults to $ACE_DISC_FEATURE_DEPTH."
        ),
    )
    parser.add_argument(
        "--disc-feature-res",
        type=parse_feature_resolutions,
        default=os.environ.get("ACE_DISC_FEATURE_RES", ""),
        dest="disc_feature_res",
        metavar="RES[,RES...]",
        help=(
            "Comma-separated UNet encoder resolutions the GAN discriminator "
            "taps, one head per level (e.g. '32,64'). Each level's channel "
            "count sets its head's width automatically, so levels may differ "
            "in channels. Single-model teacher only (refused with "
            "--teacher-moe-checkpoint). Mutually exclusive with "
            "--disc-feature-depth; when neither is set the discriminator taps "
            "the bottleneck. Defaults to $ACE_DISC_FEATURE_RES."
        ),
    )
    parser.add_argument(
        "--data-yaml",
        required=True,
        metavar="YAML",
        help="Downscaling training YAML with a train_data: section.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        dest="log_level",
        help="Logging level (DEBUG, INFO, WARNING, ...).",
    )
    parser.add_argument(
        "--teacher-num-steps",
        type=int,
        default=0,
        dest="teacher_num_steps",
        help=(
            "Teacher EDM sampler steps per training batch. 0 uses the "
            "checkpoint default."
        ),
    )
    parser.add_argument(
        "--spectral-loss-weight",
        type=float,
        default=float(os.environ.get("ACE_SPECTRAL_LOSS_WEIGHT", "0.0")),
        dest="spectral_loss_weight",
        metavar="W",
        help=(
            "Overall weight of the auxiliary spectral-matching generator loss "
            "(zonal power spectrum, student vs teacher). 0 (default) disables "
            "it and leaves the method unchanged. Currently wired for the "
            "f-distill method only. Defaults to $ACE_SPECTRAL_LOSS_WEIGHT."
        ),
    )
    parser.add_argument(
        "--spectral-band-gamma",
        type=float,
        default=float(os.environ.get("ACE_SPECTRAL_BAND_GAMMA", "0.0")),
        dest="spectral_band_gamma",
        metavar="GAMMA",
        help=(
            "High-wavenumber emphasis exponent for the spectral loss. Band "
            "weights ~ (k / k_max) ** gamma, normalized to mean 1 over included "
            "wavenumbers. 0 (default) weights all wavenumbers equally; larger "
            "values concentrate on the small-scale tail. "
            "Defaults to $ACE_SPECTRAL_BAND_GAMMA."
        ),
    )
    parser.add_argument(
        "--spectral-min-wavenumber",
        type=int,
        default=int(os.environ.get("ACE_SPECTRAL_MIN_WAVENUMBER", "0")),
        dest="spectral_min_wavenumber",
        metavar="K",
        help=(
            "Exclude zonal wavenumbers below this index from the spectral loss, "
            "so it does not spend its budget on the large scales the "
            "distribution-matching term already reproduces. 0 (default) "
            "includes all. Defaults to $ACE_SPECTRAL_MIN_WAVENUMBER."
        ),
    )
    parser.add_argument(
        "--dryrun",
        action="store_true",
        help="Load teacher, build one batch, run one forward pass, and exit.",
    )
    parser.add_argument(
        "--val-dataset",
        default=None,
        dest="val_dataset",
        metavar="ZARR",
        help=(
            "Path to a pre-saved teacher validation zarr produced by "
            "generate_val_dataset.py (time, ensemble, lat, lon). "
            "When set together with --val-data-yaml, the best student "
            "checkpoint (by validation RMSE) is saved in ACE format."
        ),
    )
    parser.add_argument(
        "--val-data-yaml",
        default=None,
        dest="val_data_yaml",
        metavar="YAML",
        help=(
            "Downscaling data YAML describing the coarse validation split. "
            "Must cover the same time steps as --val-dataset."
        ),
    )
    parser.add_argument(
        "--early-stop-patience",
        type=int,
        default=int(os.environ.get("ACE_EARLY_STOP_PATIENCE", "0")),
        dest="early_stop_patience",
        metavar="N",
        help=(
            "Stop training once N consecutive validations pass with no "
            "improvement in ANY best-student selector (CRPS, tail, or "
            "spectral). 0 (default) disables early stopping. Only active when "
            "--val-dataset/--val-data-yaml are set. Defaults to "
            "$ACE_EARLY_STOP_PATIENCE."
        ),
    )
    parser.add_argument(
        "--spec-patience-window",
        type=int,
        default=int(os.environ.get("ACE_SPEC_PATIENCE_WINDOW", "5")),
        dest="spec_patience_window",
        metavar="W",
        help=(
            "Rolling-median window (in validations) for the spectral "
            "(best_student_spec.ckpt) and density (best_student_density.ckpt) "
            "selectors and their early-stop improvement signals; smooths the "
            "noisy per-validation spec_mae_mean and density_dev (default 5). "
            "Defaults to $ACE_SPEC_PATIENCE_WINDOW."
        ),
    )
    parser.add_argument(
        "--keep-checkpoints",
        type=_positive_int,
        default=_positive_int(os.environ.get("ACE_KEEP_CHECKPOINTS", "5")),
        dest="keep_checkpoints",
        metavar="N",
        help=(
            "Number of most recent raw FastGen .pth checkpoints to keep "
            "(default 5). Each holds the student, fake score, discriminator "
            "and optimizer states, and runs share Weka; resume needs only the "
            "latest. best_student*.ckpt files are never pruned. Defaults to "
            "$ACE_KEEP_CHECKPOINTS."
        ),
    )
    parser.add_argument(
        "--combined-tolerance",
        type=float,
        default=float(os.environ.get("ACE_COMBINED_TOLERANCE", "1.05")),
        dest="combined_tolerance",
        metavar="TOL",
        help=(
            "Combined-selector 'within range' multiplier: a metric counts as "
            "near its all-time best when metric <= best * TOL (default 1.05). "
            "Defaults to $ACE_COMBINED_TOLERANCE."
        ),
    )
    parser.add_argument(
        "--combined-improvement",
        type=float,
        default=float(os.environ.get("ACE_COMBINED_IMPROVEMENT", "0.95")),
        dest="combined_improvement",
        metavar="IMP",
        help=(
            "Combined-selector 'substantial improvement' multiplier: a metric "
            "counts as substantially improved when metric <= best * IMP "
            "(default 0.95). Defaults to $ACE_COMBINED_IMPROVEMENT."
        ),
    )
    parser.add_argument(
        "--combined-keep",
        type=int,
        default=int(os.environ.get("ACE_COMBINED_KEEP", "3")),
        dest="combined_keep",
        metavar="K",
        help=(
            "Number of most-recent combined tail+spectral candidate "
            "checkpoints (best_student_combined_<iteration>.ckpt) retained; "
            "older ones are pruned. 0 disables the combined selector "
            "(default 3). Defaults to $ACE_COMBINED_KEEP."
        ),
    )
    parser.add_argument(
        "--density-selector",
        action="store_true",
        default=os.environ.get("ACE_DENSITY_SELECTOR", "").lower()
        in ("1", "true", "yes"),
        dest="density_selector",
        help=(
            "Also save best_student_density.ckpt, the checkpoint with the "
            "lowest rolling median (--spec-patience-window) of the mean "
            "val/density_dev (mid-magnitude band mass-fraction error; "
            "PRATEsfc 50-600 mm/day). A new best also resets early stopping. "
            "Off by default. Defaults to "
            "$ACE_DENSITY_SELECTOR (1/true/yes)."
        ),
    )
    parser.add_argument(
        "opts",
        default=None,
        nargs=argparse.REMAINDER,
        help="FastGen config overrides in '- path.key=value' form.",
    )
    args = parser.parse_args()
    if args.disc_feature_res is not None and args.disc_feature_depth is not None:
        parser.error(
            "--disc-feature-res ($ACE_DISC_FEATURE_RES) and --disc-feature-depth "
            "($ACE_DISC_FEATURE_DEPTH) are mutually exclusive; set only one."
        )
    if args.disc_feature_res is not None and args.teacher_moe_checkpoint:
        # The MoE checkpoint takes precedence over --teacher-checkpoint, so a
        # set --teacher-moe-checkpoint always means an MoE teacher.
        parser.error(
            "--disc-feature-res ($ACE_DISC_FEATURE_RES) supports a single-model "
            "teacher only (--teacher-checkpoint), not an MoE teacher "
            "(--teacher-moe-checkpoint / $ACE_TEACHER_MOE_CKPT). Use "
            "--disc-feature-depth instead."
        )
    return args


def _default_output_root_to_agent_dir() -> None:
    """Use ``$AGENT_OUTPUT_DIR`` as FastGen's output root unless one is set.

    Agent-VM gantry jobs get a per-experiment ``AGENT_OUTPUT_DIR`` on Weka that
    survives preemption and ``gantry resume``; ``/results`` does not.  Writing
    the FastGen checkpoints, ``wandb_id.txt`` and the best-student sidecar
    there lets a restarted job pick up its own state.  FastGen resolves
    ``save_path`` from the environment on access, so this must run before
    the config is used.
    """
    agent_dir = os.environ.get("AGENT_OUTPUT_DIR", "").strip()
    if agent_dir and not os.environ.get("FASTGEN_OUTPUT_ROOT", "").strip():
        os.environ["FASTGEN_OUTPUT_ROOT"] = agent_dir


def main() -> None:
    warnings.filterwarnings("ignore", "Grad strides do not match bucket view strides")

    # Set forkserver before any CUDA/distributed init so zarr DataLoader workers
    # start in a clean process without an inherited CUDA context, preventing hangs.
    multiprocessing.set_start_method("forkserver", force=True)

    # Parse args first so that `--help` exits before any FastGen imports.
    args = _parse_args()
    _default_output_root_to_agent_dir()

    # FastGen loads ACE checkpoints with weights_only=True, but ACE checkpoints
    # contain numpy C types that aren't in PyTorch's default allowlist. Patch
    # torch.load globally before FastGen is imported so every load site is covered.
    import functools

    import torch as _torch

    _orig_load = _torch.load

    @functools.wraps(_orig_load)
    def _patched_load(*args, **kwargs):
        kwargs["weights_only"] = False
        return _orig_load(*args, **kwargs)

    _torch.load = _patched_load

    # Defer all FastGen imports until after arg parsing so `--help` works
    # in environments without the full FastGen dependency chain installed.
    import fastgen.utils.distributed.ddp as _fastgen_ddp
    import fastgen.utils.logging_utils as logger
    from fastgen.configs.config_utils import override_config_with_opts, serialize_config
    from fastgen.configs.instantiate import LazyCall as L
    from fastgen.trainer import Trainer
    from fastgen.utils.distributed import is_rank0, world_size
    from fastgen.utils.distributed.collectives import clean_up, synchronize
    from fastgen.utils.env import set_env_vars
    from omegaconf import DictConfig

    # Output-variable names for panel labels; filled once the teacher loads.
    _ace_channel_names: list[str] = []
    logger.set_log_level(args.log_level)

    # Render non-RGB ACE outputs as per-channel W&B sample-media panels.
    _install_wandb_media_patch(_ace_channel_names)

    if not args.teacher_checkpoint and not args.teacher_moe_checkpoint:
        raise ValueError(
            "Provide --teacher-checkpoint / $ACE_TEACHER_CKPT "
            "or --teacher-moe-checkpoint / $ACE_TEACHER_MOE_CKPT."
        )

    # ------------------------------------------------------------------
    # 1. Import and optionally override the FastGen spike config.
    # ------------------------------------------------------------------
    if not args.config.endswith(".py"):
        raise ValueError(f"--config must be a .py file, got: {args.config!r}")
    config_module_name = args.config.replace("/", ".").replace(".py", "")
    spike_module = importlib.import_module(config_module_name)
    config: BaseConfig = spike_module.create_config()
    if args.opts:
        config = override_config_with_opts(config, args.opts)
    # FastGen v0.2.0 defaults log_config.name to None (its own loader fills in
    # the config file name) and save_path asserts on it; keep v0.1.0's default.
    if config.log_config.name is None:
        config.log_config.name = "debug"

    # ------------------------------------------------------------------
    # 2. DDP init — must precede any CUDA allocation.
    # ------------------------------------------------------------------
    if config.trainer.ddp or config.trainer.fsdp:
        if not torch.distributed.is_available():
            raise RuntimeError(
                "torch.distributed not available. Check your PyTorch install."
            )
        _fastgen_ddp.init(required=True)
        logger.info(f"DDP initialised, world_size={world_size()}")
    else:
        logger.info("Running without DDP/FSDP.")

    _set_cuda_backend(config)

    # ------------------------------------------------------------------
    # 3. Load ACE teacher checkpoint.
    #
    #    Supports two formats:
    #    - Single DiffusionModel (.ckpt): use --teacher-checkpoint
    #    - Bundled DenoisingMoEPredictor (.ckpt): use --teacher-moe-checkpoint
    # ------------------------------------------------------------------
    from fme.downscaling.models import DiffusionModel
    from fme.downscaling.predictors.serial_denoising import DenoisingMoEPredictor

    teacher_model: DiffusionModel | DenoisingMoEPredictor
    if args.teacher_moe_checkpoint:
        from fme.downscaling.predictors import DenoisingMoEBundledConfig

        moe_cfg = DenoisingMoEBundledConfig(
            mixture_of_experts_path=args.teacher_moe_checkpoint
        )
        requirements = moe_cfg.data_requirements
        teacher_model = moe_cfg.build()
        logger.info(f"MoE teacher loaded from {args.teacher_moe_checkpoint!r}")
    else:
        ckpt_config = CheckpointModelConfig(
            checkpoint_path=args.teacher_checkpoint,
            fine_coordinates_path=args.teacher_fine_coords,
        )
        requirements = ckpt_config.data_requirements
        teacher_model = ckpt_config.build()
        logger.info(f"Teacher loaded from {args.teacher_checkpoint!r}")
    if args.expert_index is not None and not isinstance(
        teacher_model, DenoisingMoEPredictor
    ):
        raise ValueError(
            "--expert-index / $ACE_EXPERT_INDEX requires an MoE teacher "
            "(--teacher-moe-checkpoint)."
        )
    teacher = AceDiffusionTeacher(teacher_model, expert_index=args.expert_index)
    if args.expert_index is not None:
        logger.info(
            f"Single-expert teacher: expert_index={args.expert_index}, "
            f"sigma range [{teacher._sigma_min}, {teacher._sigma_max}] "
            "(no dispatch)."
        )

    # ------------------------------------------------------------------
    # 3b. Override input_shape channel count from the teacher.
    #
    #     The spike configs derive C_out from ACE_C_OUT, which must be set
    #     manually and can disagree with the actual teacher (e.g. a MoE bundle
    #     whose primary expert has fewer output channels than the full ensemble).
    #     Overriding here after the teacher loads is the authoritative source.
    # ------------------------------------------------------------------

    _ref_model = (
        teacher_model._primary
        if isinstance(teacher_model, DenoisingMoEPredictor)
        else teacher_model
    )
    c_out_teacher = len(_ref_model.out_packer.names)
    # Label the sample-media panels with the output-variable names (see
    # _install_wandb_media_patch above).
    _ace_channel_names[:] = list(_ref_model.out_packer.names)
    c_out_config = config.model.input_shape[0]
    if c_out_config != c_out_teacher:
        logger.warning(
            f"input_shape channel count ({c_out_config}) does not match "
            f"teacher out_packer ({c_out_teacher}); overriding."
        )
    config.model.input_shape[0] = c_out_teacher
    logger.info(
        f"input_shape set to {list(config.model.input_shape)} "
        f"(C_out={c_out_teacher} from teacher)"
    )

    # ------------------------------------------------------------------
    # 3c. Auto-configure the DMD2 discriminator from the teacher's UNet.
    #
    #     The default Discriminator_EDM_CIFAR10_Config uses in_channels=256
    #     at all_res=[32,16,8], which won't match ACE's 512×512 UNet.  We
    #     introspect the loaded UNet's encoder blocks and replace the
    #     discriminator with one that matches the deepest encoder level
    #     (bottleneck features — most semantically rich, single channel count).
    #     --disc-feature-depth moves that single tap toward finer levels;
    #     --disc-feature-res taps one or more levels by resolution, each head
    #     sized to its level's channel count (single-model teacher only).
    # ------------------------------------------------------------------
    if hasattr(config.model, "discriminator"):
        from fastgen.networks.discriminators import Discriminator_EDM as _DiscEDM

        enc_info = teacher.encoder_feature_info()
        if args.disc_feature_res is not None:
            disc_kwargs = discriminator_edm_kwargs(enc_info, args.disc_feature_res)
            config.model.discriminator = L(_DiscEDM)(**disc_kwargs)
            tapped = sorted(disc_kwargs["feature_indices"])
            logger.info(
                f"DMD2 discriminator: feature_indices={tapped} "
                "(finest to coarsest, from --disc-feature-res), "
                f"resolutions={[enc_info[i][2] for i in tapped]}, "
                f"in_channels={[enc_info[i][1] for i in tapped]}, "
                f"all_res={disc_kwargs['all_res']}"
            )
        else:
            disc_feature_depth = args.disc_feature_depth or 0
            # enc_info: [(block_key, out_channels, resolution), ...]
            # finest→coarsest, so the last entry is the deepest/bottleneck
            # (coarsest) level.
            deepest_idx = len(enc_info) - 1
            # Tap level = deepest minus the requested offset (toward finer
            # res). Clamp into range so an over-large offset just lands on the
            # finest level.
            feature_idx = max(0, deepest_idx - disc_feature_depth)
            _, disc_channels, disc_res = enc_info[feature_idx]
            all_res = [res for _, _, res in enc_info]
            config.model.discriminator = L(_DiscEDM)(
                feature_indices={feature_idx},
                all_res=all_res,
                in_channels=disc_channels,
            )
            logger.info(
                f"DMD2 discriminator: feature_index={feature_idx} "
                f"(depth offset {disc_feature_depth} from deepest {deepest_idx}), "
                f"resolution={disc_res}, all_res={all_res}, "
                f"in_channels={disc_channels}"
            )

    # ------------------------------------------------------------------
    # 4. Inject teacher into FastGen config as a deepcopy factory.
    #
    #    FastGen calls instantiate(config.model.net) twice: once for the
    #    student (self.net) and once for the teacher copy (self.teacher).
    #    Using L(_copy_ace_teacher) ensures each call returns an independent
    #    deepcopy so freezing the teacher-copy never affects the student.
    # ------------------------------------------------------------------
    _set_teacher_as_net(config, teacher)

    # Strip EMA callbacks — they fire on EMA objects that no longer exist.
    config.trainer.callbacks = DictConfig(
        {k: v for k, v in config.trainer.callbacks.items() if not k.startswith("ema")}
    )

    # ------------------------------------------------------------------
    # 5. Build ACE data pipeline (coarse-only).
    #
    #    We pass a NonDistributed-backed Distributed so ACE's sampler logic
    #    stays on the single-rank path.  FastGen's DDP wrapper handles
    #    gradient synchronisation across model replicas; each rank sees the
    #    same full dataset (acceptable for the spike).
    # ------------------------------------------------------------------
    data_cfg = _load_data_config(args.data_yaml)
    data_cfg.shuffle = True
    ace_dist = Distributed(force_non_distributed=True)
    train_data = data_cfg.build(requirements=requirements, dist=ace_dist)
    condition_builder = AceConditionBuilder(
        teacher_model, teacher, teacher_num_steps=args.teacher_num_steps
    )

    fine_h, fine_w = config.model.input_shape[1], config.model.input_shape[2]
    coarse_patch_yx = (
        fine_h // teacher_model.downscale_factor,
        fine_w // teacher_model.downscale_factor,
    )
    domain_h, domain_w = train_data.shape
    # Only patch when the domain is strictly larger than the patch in both dims.
    # If domain <= patch in either dim, drop_partial_patches would silently drop
    # every patch and the loader would yield nothing.
    if domain_h > coarse_patch_yx[0] and domain_w > coarse_patch_yx[1]:
        patch_extent_yx: tuple[int, int] | None = coarse_patch_yx
    else:
        patch_extent_yx = None
    logger.info(
        f"domain={domain_h}x{domain_w} coarse_patch={coarse_patch_yx} "
        f"patch_extent_yx={patch_extent_yx}"
    )
    ace_loader = AceInfiniteDataLoader(
        data=train_data,
        condition_builder=condition_builder,
        batch_size=data_cfg.batch_size,
        patch_extent_yx=patch_extent_yx,
        shuffle=patch_extent_yx is not None,
        random_offset=patch_extent_yx is not None,
    )
    config.dataloader_train = ace_loader

    # ------------------------------------------------------------------
    # 6. Recompute gradient-accumulation rounds using the real batch size.
    # ------------------------------------------------------------------
    if getattr(config.trainer, "batch_size_global", None) is not None:
        per_gpu = data_cfg.batch_size
        total = per_gpu * world_size()
        accum_rounds = max(config.trainer.batch_size_global // total, 1)
        effective_global = accum_rounds * total
        if effective_global != config.trainer.batch_size_global:
            logger.critical(
                f"batch_size_global={config.trainer.batch_size_global} is not "
                f"divisible by per_gpu × world_size ({per_gpu} × {world_size()} "
                f"= {total}). Effective global batch size: {effective_global}."
            )
        config.trainer.grad_accum_rounds = accum_rounds

    # ------------------------------------------------------------------
    # 7. Checkpointer, S3 credentials, config snapshot.
    # ------------------------------------------------------------------
    config.trainer.checkpointer.save_dir = (
        f"{config.log_config.save_path}/{config.trainer.checkpointer.save_dir}"
    )
    # v0.2.0: credentials come from files in config.credentials_dir
    # (s3.json, wandb_api.txt, ...). override=False keeps secrets that the
    # scheduler already injected into the environment (e.g. WANDB_API_KEY).
    set_env_vars(config.credentials_dir, override=False)
    if is_rank0():
        serialize_config(
            config,
            return_type="file",
            path=config.log_config.save_path,
            filename="config.yaml",
        )

    # ------------------------------------------------------------------
    # 8. Dryrun smoke test — verify shapes before launching real training.
    # ------------------------------------------------------------------
    if args.dryrun:
        logger.info("Dryrun: verifying teacher sampling and batch shapes.")
        teacher.freeze()
        batch = next(iter(ace_loader))
        logger.info(
            f"Dryrun OK — real: {tuple(batch['real'].shape)}, "
            f"condition: {tuple(batch['condition'].shape)}"
        )
        return

    # ------------------------------------------------------------------
    # 8b. Optional spectral-matching auxiliary loss (f-distill only).
    #     Swap the method class for the spectral-aware subclass and build the
    #     loss module; it is attached to the model after instantiation.
    # ------------------------------------------------------------------
    spectral_loss = None
    if args.spectral_loss_weight > 0.0:
        from fme.downscaling.distillation._lazy_target import lazy_target_name
        from fme.downscaling.distillation.spectral_method import AceFdistillModel
        from fme.downscaling.spectral_loss import SpectralMatchingLossConfig

        # LazyCall stores _target_ as the class object (dataclasses become
        # strings); normalize to a name that works for either form.
        target_name = lazy_target_name(config.model_class.get("_target_", None))
        if not target_name.endswith("FdistillModel"):
            raise ValueError(
                "--spectral-loss-weight is currently wired for the f-distill "
                f"method only, but model_class is {target_name!r}."
            )
        spectral_loss = SpectralMatchingLossConfig(
            band_gamma=args.spectral_band_gamma,
            min_wavenumber=args.spectral_min_wavenumber,
        ).build(list(_ref_model.out_packer.names))
        config.model_class = L(AceFdistillModel)(config=None)
        logger.info(
            f"Spectral matching loss enabled: weight={args.spectral_loss_weight} "
            f"band_gamma={args.spectral_band_gamma} "
            f"min_wavenumber={args.spectral_min_wavenumber}"
        )

    # ------------------------------------------------------------------
    # 9. Instantiate FastGen model and run training.
    # ------------------------------------------------------------------
    model = _instantiate_fastgen_model(config)
    if spectral_loss is not None:
        model.set_spectral_loss(spectral_loss, args.spectral_loss_weight)
    synchronize()

    # ------------------------------------------------------------------
    # 9b. Build the best-student validation callback (if enabled) *before* the
    #     trainer, so early stopping can inject an AutoResume referencing it
    #     (FastGen polls auto_resume each iteration to decide whether to stop).
    # ------------------------------------------------------------------
    early_stop_patience = args.early_stop_patience or None
    best_student_callback: BestStudentCheckpointCallback | None = None
    if args.val_dataset and args.val_data_yaml:
        val_data_cfg = _load_data_config(args.val_data_yaml)
        val_data_cfg.shuffle = False
        ace_dist_val = Distributed(force_non_distributed=True)
        coarse_val_data = val_data_cfg.build(
            requirements=requirements, dist=ace_dist_val
        )
        # Separate directory so evaluation jobs can mount just these files
        # without downloading all the raw .pth training checkpoints.
        best_student_dir = os.path.join(
            config.log_config.save_path, "student_checkpoints"
        )
        os.makedirs(best_student_dir, exist_ok=True)
        best_student_path = os.path.join(best_student_dir, "best_student.ckpt")
        best_student_tail_path = os.path.join(
            best_student_dir, "best_student_tail.ckpt"
        )
        best_student_spec_path = os.path.join(
            best_student_dir, "best_student_spec.ckpt"
        )
        best_student_density_path = (
            os.path.join(best_student_dir, "best_student_density.ckpt")
            if args.density_selector
            else None
        )
        # Sidecar holding the callback's selection state (bests + early-stop
        # counter) so a preemption + relaunch against the same save_path
        # resumes cleanly rather than resetting the bests.
        best_student_state_path = os.path.join(
            best_student_dir, "best_student_state.pt"
        )
        # The config baked into the saved student checkpoint must match the
        # architecture the student was initialised from (see AceDiffusionTeacher:
        # expert `expert_index`, or the last/high-noise expert when distilling the
        # whole MoE into one net). Using ``_primary`` (always experts[0], the
        # low-noise expert) wrote a 128-wide config over 256-wide expert-1 weights
        # for the Student-Hi run, which then fails to reload.
        if isinstance(teacher_model, DenoisingMoEPredictor):
            student_expert_index = (
                args.expert_index
                if args.expert_index is not None
                else len(teacher_model._experts) - 1
            )
            _teacher_diffusion_model: DiffusionModel = teacher_model._experts[
                student_expert_index
            ]
        else:
            _teacher_diffusion_model = teacher_model
        # hi_cascade validation cascades the trained Hi student through a frozen
        # Lo student; load it here (as its own DiffusionModel architecture) and
        # unwrap to the bare UNetDiffusionModule the sampler expects.
        frozen_lo_net = None
        if args.val_mode == "hi_cascade":
            if not args.frozen_lo_checkpoint:
                raise ValueError(
                    "--val-mode hi_cascade requires --frozen-lo-checkpoint "
                    "(or $ACE_FROZEN_LO_CKPT)."
                )
            frozen_lo_model = CheckpointModelConfig(
                checkpoint_path=args.frozen_lo_checkpoint
            ).build()
            frozen_lo_net = _unwrap_denoiser(frozen_lo_model.module)
            frozen_lo_net.eval()
            logger.info(
                f"Frozen Lo student loaded from {args.frozen_lo_checkpoint!r} "
                f"for hi_cascade validation "
                f"(steps={args.frozen_lo_steps}, "
                f"sigma_min={args.frozen_lo_sigma_min})."
            )
        # Combined tail+spectral candidates land next to the other best-student
        # checkpoints; --combined-keep 0 disables the selector entirely (the
        # keep value passed then is irrelevant but must satisfy the ctor).
        combined_checkpoint_dir = best_student_dir if args.combined_keep > 0 else None
        best_student_callback = BestStudentCheckpointCallback(
            val_dataset_path=args.val_dataset,
            coarse_val_data=coarse_val_data,
            teacher_model=_teacher_diffusion_model,
            best_checkpoint_path=best_student_path,
            coarse_patch_yx=coarse_patch_yx,
            student_sample_steps=config.model.student_grid_cfg.steps,
            best_tail_checkpoint_path=best_student_tail_path,
            best_spec_checkpoint_path=best_student_spec_path,
            best_density_checkpoint_path=best_student_density_path,
            early_stop_patience=early_stop_patience,
            spec_patience_window=args.spec_patience_window,
            combined_checkpoint_dir=combined_checkpoint_dir,
            combined_tolerance=args.combined_tolerance,
            combined_improvement=args.combined_improvement,
            combined_keep=max(args.combined_keep, 1),
            state_checkpoint_path=best_student_state_path,
            validation_mode=args.val_mode,
            frozen_lo_net=frozen_lo_net,
            frozen_lo_sample_steps=args.frozen_lo_steps,
            frozen_lo_sigma_min=args.frozen_lo_sigma_min,
        )
        logger.info(
            f"BestStudentCheckpointCallback active: val={args.val_dataset}, "
            f"best_ckpt={best_student_path}, "
            f"best_tail_ckpt={best_student_tail_path}, "
            f"best_spec_ckpt={best_student_spec_path}, "
            f"best_density_ckpt={best_student_density_path}, "
            f"combined_dir={combined_checkpoint_dir}, "
            f"combined_tolerance={args.combined_tolerance}, "
            f"combined_improvement={args.combined_improvement}, "
            f"combined_keep={args.combined_keep}, "
            f"state_ckpt={best_student_state_path}, "
            f"validation_mode={args.val_mode}, "
            f"student_sample_steps={config.model.student_grid_cfg.steps}, "
            f"early_stop_patience={early_stop_patience}, "
            f"spec_patience_window={args.spec_patience_window}"
        )
        # Resume observability: the callback restored its bests in __init__ if a
        # sidecar was present (it logs the restored values itself); note the
        # fresh-start case here so a clean vs resumed launch is visible in logs.
        if os.path.exists(best_student_state_path):
            logger.info(
                "Resuming best-student selection state from "
                f"{best_student_state_path} (see restored bests above)."
            )
        else:
            logger.info(
                "No prior best-student selection state found at "
                f"{best_student_state_path}; starting selection from scratch."
            )

    logger.info("Initialising FastGen Trainer...")
    # Early stopping needs both an active validation callback and a patience > 0;
    # otherwise the trainer keeps FastGen's default NoOpAutoResume.
    auto_resume = (
        _EarlyStopAutoResume(best_student_callback)
        if best_student_callback is not None and early_stop_patience is not None
        else None
    )
    # FastGen v0.2.0 builds auto-resume from config.trainer.auto_resume (a
    # LazyCall spec) and no longer takes an instance; it is only used in
    # Trainer.run(), so the live instance is attached after construction.
    fastgen_trainer = Trainer(config)
    if auto_resume is not None:
        fastgen_trainer.auto_resume = auto_resume
    fastgen_trainer.callbacks._callbacks["ckpt_pruner"] = _CheckpointPruner(
        save_dir=config.trainer.checkpointer.save_dir,
        max_to_keep=args.keep_checkpoints,
    )
    if best_student_callback is not None:
        fastgen_trainer.callbacks._callbacks["best_student"] = best_student_callback

    synchronize()

    fastgen_trainer.run(model)
    synchronize()

    clean_up()
    logger.info("Training finished.")


if __name__ == "__main__":
    warnings.filterwarnings("ignore", "Grad strides do not match bucket view strides")
    os.environ.setdefault("FME_DISTRIBUTED_BACKEND", "none")
    with Distributed.context():
        main()
