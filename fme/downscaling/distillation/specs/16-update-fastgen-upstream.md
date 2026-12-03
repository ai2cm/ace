# 16 — Update FastGen to upstream v0.2.0+

> **Status: proposed (2026-12-03).** Do it together with spec 14 (teacher retrain)
> so baselines are re-established once, not twice. Interacts with spec 01
> (FastGen as a pip extra): if 01 lands first, this becomes a version bump of the
> extra; otherwise bump the submodule.

## Current state

- `FastGen/` submodule pinned at `123e6a2` (tag `v0.1.0`). Upstream
  (`NVlabs/FastGen`) is 16 commits ahead as of 2026-12-03, including the
  **v0.2.0** release (`deb93e6`, 2026-10-28), a large refactor (~14.7k lines
  added, ~5.8k removed under `fastgen/`). Later commits are mostly docs, CI and a
  CIFAR-10 LADD FID fix (`14d1141`).
- Our integration imports (in `fastgen_train.py`, `fastgen_teacher.py`,
  `fastgen_loader.py`, `spectral_method.py` and related files) were checked by
  name against `origin/HEAD`. Name checks only; behaviour still needs testing:

| Symbol | At upstream HEAD |
|---|---|
| `Trainer`, `FastGenNetwork`, `Discriminator_EDM`, `EDMNoiseSchedule`, `FdistillModel`, `BaseConfig`, `override_config_with_opts`, `serialize_config`, `set_cuda_backend`, `is_rank0`, `world_size`, `instantiate`, `LazyCall` | present |
| `fastgen.utils.io_utils.set_env_vars` | moved to `fastgen.utils.env.set_env_vars` |
| `fastgen.utils.distributed.clean_up`, `synchronize` | moved to `fastgen.utils.distributed.collectives` |
| `fastgen.callbacks.wandb.to_wandb` | removed; `WandbCallback` rewritten (`MediaEntry`, `LogModule`) |

## Why now

- **Multi-level discriminator support.** v0.2.0 `Discriminator_EDM` takes
  `in_channels: int | Sequence[int]`, one per entry in `all_res`. Taps at levels
  with different channel counts no longer need the subclass spec 12 planned,
  which makes multi-level discriminator arms cheap for the GAN-level sweeps.
- Upstream bug fixes (network `sample`/`reset_parameters`, import fallbacks),
  a `torch_compile` flag, FSDP optimizer checkpointing.
- Staying on v0.1.0 makes every later upstream fix a bigger merge.

## Scope

1. Bump to the `v0.2.0` tag or later (pick the newest commit whose changes are
   reviewed; record the choice in `ARCHITECTURE.md` and `specs/README.md`
   "FastGen facts").
2. Fix the moved imports above.
3. Re-implement the W&B media patch (`fastgen_train.py`, "Patch FastGen's
   to_wandb": renders each channel of ACE's C != 3 outputs as its own panel) against the
   new `WandbCallback`, or drop it if the new callback handles non-RGB tensors.
4. Re-verify every runtime patch listed in `ARCHITECTURE.md` ("Runtime patches in
   `fastgen_train.py`") and the teacher deepcopy factory (`_copy_ace_teacher`)
   against the rewritten `checkpointer.py`, `autoresume.py`, `distributed/ddp.py`
   and `lr_scheduler.py`. Old FastGen `.pth` training checkpoints need not
   resume (teachers and students are being retrained).
5. Make `--disc-feature-depth` accept several levels and pass per-level
   `in_channels` (supersedes spec 12 Task A's subclass). Consider taking target
   resolutions (e.g. `32,64`) instead of offsets from the bottleneck, since
   offsets map to different resolutions per teacher architecture.
6. Dependencies: upstream now pins `diffusers==0.40.0`, `transformers==5.15.0`,
   `torchao==0.16.0`, `torch>=2.10,<2.11`, `torchvision<0.26`, and still
   `numpy<2.0.0` (do not install that pin into fme). Check whether
   `transformers` 5.x drops the `huggingface-hub<1.0` cap, which would remove
   the two-step install in `../README.md`. Update the README install command and
   rebuild the distillation image (`docker/Dockerfile`, `latest_distillation_image.txt`);
   re-check the `fastgen/third_party/annotators/__init__.py` packaging workaround.

## Acceptance

- `PYTHONPATH=$PWD/FastGen python -m pytest fme/downscaling/distillation` passes
  (98 tests passed on v0.1.0 on 2026-12-03).
- A short f-distill smoke run (single GPU, a few hundred steps) trains, validates,
  logs media to W&B and writes `best_student.ckpt`; a multi-GPU run resumes from
  its own FastGen checkpoint after a restart.
- One f-distill run on the spec-14 teacher matches the v0.1.0 run on the same
  teacher within run-to-run noise on CRPS, band ratios (spec 15) and PSD bands,
  or the differences are explained by upstream changes.
