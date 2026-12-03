# Productionization specs for the distillation pipeline

This folder contains self-contained task specs for turning the distillation
spike (`fme/downscaling/distillation/`) into a durable, reviewable pipeline
that can be merged to `main`.  Each spec is written to be executed
independently by an agent **without re-exploring the codebase** — required
file paths, verified behaviors, and pitfalls are stated inline.

Before starting any task, read (both co-located with this folder):

- `../ARCHITECTURE.md` — how ACE plugs into FastGen, the three layers of
  noise-schedule parameters, per-teacher parameter table, runtime patches.
- `../README.md` — current (spike-era) run instructions.

## Task index and suggested order

| Spec | Title | Depends on |
|---|---|---|
| `01-fastgen-optional-dependency.md` | Install FastGen as an optional pip extra; drop the submodule | — |
| `02-teacher-derived-parameters.md` | Derive channels/noise/sigma parameters from the teacher checkpoint; delete `ACE_*` env vars | — |
| `03-yaml-config-interface.md` | Replace Python spike configs with a YAML-loaded `DistillationConfig` | 02 |
| `04-entrypoint-refactor.md` | Decompose `fastgen_train.py`; contain the global runtime patches | 02, 03 |
| `05-experiment-launcher.md` | Replace `run.sh` with a teacher registry + durable submission path | 03 |
| `06-testing-and-ci.md` | Test strategy for an optional heavyweight dependency | 01 |
| `07-docs.md` | Consolidate README/ARCHITECTURE; user-facing docs | all |
| `08-known-gaps-and-hardening.md` | Backlog of known correctness/robustness gaps | — |
| `09-inference-sigma-schedule-fidelity.md` | Carry the trained sigma list into the exported checkpoint; stop re-deriving it at inference | — |
| `10-share-generation-postprocessing.md` | Single-source the residual base + reuse `postprocess_generated` in validation (de-dup the logic that caused the residual-base bug) | — |
| `11-spectral-matching-loss.md` | Auxiliary spectral-matching loss penalizing the student's high-k PSD deficit | — |
| `12-multi-tap-discriminator.md` | Multi-head (multi-scale) GAN discriminator: test FastGen's multiple-`feature_indices` critic on the lo-noise expert | 10 |
| `13-spectral-aware-early-stopping.md` | Spectral-based checkpoint selector + patience early stop, so runs stop at their spectral optimum instead of drifting (saves compute; makes cross-run comparison honest) | — |
| `14-retrain-prate-teacher.md` | Retrain the PRATEsfc-only teacher (new upsampling default + paper updates); regenerate val zarr, update launcher, re-baseline. Blocked on the user's config | — |
| `15-mid-magnitude-density-metric.md` | Log student/teacher mass-fraction ratios over fixed precip bands (50–600 mm/day) in validation, from the callback's existing fixed-edge histograms | — |
| `16-update-fastgen-upstream.md` | Bump FastGen v0.1.0 → v0.2.0+: fix moved imports, redo the W&B media patch, re-verify runtime patches; v0.2.0 discriminator takes per-level channels (multi-level taps) | with 14 |
| `16-15-subtasks.md` | Parallel agent briefs T1–T5 for specs 15 and 16, single-model scope (bump, W&B patch, `--disc-feature-res` API, Beaker verification, density metric) | 15, 16 |

Tasks 01 and 02 are independent and unblock everything else; do them first.
Tasks 11–16 are research/experiment specs (not part of the refactor series).
Specs 11 and 13 are implemented. Do 14, 15 and 16 before the GAN-level sweeps (14 and 16 together, so baselines are re-run once).

## Shared context (verified 2026-06-10)

**Repo conventions (from `AGENTS.md`, binding for all tasks):**

- Config classes loaded from user YAML end in `Config`; validate in
  `__post_init__`, not at runtime.  YAML is parsed with
  `dacite.from_dict(..., config=dacite.Config(strict=True))`.
- Checkpoint-loading backward compatibility is critical for *inference*;
  training-side compat may be broken with deprecation warnings.
- New functionality needs tests (`python -m pytest`, conda env `fme`);
  pre-commit runs ruff, ruff-format, mypy.  `isinstance` checks and
  `type: ignore` require written justification.
- Branch naming: `feature/...`, `refactor/...`, etc.  Atomic commits.

**FastGen facts:**

- Git submodule at repo root `FastGen/`, pinned to upstream tag `v0.2.0`
  (`NVlabs/FastGen @ deb93e6`, "FastGen v0.2.0 (#45)", bumped 2026-12-03 from
  `v0.1.0` / `123e6a2`).  The later upstream commits up to `14d1141` touch only
  docs, CI and one CIFAR-10 LADD example config, so `v0.2.0` is the newest code
  we need.  Working tree is clean — **we carry no patches**, so installing the
  same commit from GitHub is lossless.
- It is pip-installable (`docker/Dockerfile`, `distillation` stage, does
  `uv pip install /tmp/fastgen/ --system`).  Since v0.2.0 it packages with
  `find_namespace_packages()`, so the old `touch
  fastgen/third_party/annotators/__init__.py` workaround is gone.
- v0.2.0 moved symbols we use: `LazyCall`/`instantiate` →
  `fastgen.configs.instantiate`; `set_env_vars` → `fastgen.utils.env` (now
  takes a credentials directory, `config.credentials_dir`); `clean_up`,
  `synchronize` → `fastgen.utils.distributed.collectives`;
  `config.model.student_sample_steps` → `config.model.student_grid_cfg.steps`;
  `Trainer(config)` builds auto-resume from `config.trainer.auto_resume`;
  `fastgen.callbacks.wandb.to_wandb` is gone (`WandbCallback` rewritten).
  Config classes are now slotted `attrs` classes, so assigning a field that
  does not exist raises instead of silently adding it.
- Import-time dependency chain (observed): `loguru`, `ftfy`, `einops`,
  `imageio`, `Pillow`, `omegaconf`, `attrs`, `diffusers`, `scipy`,
  `numpy`, `torch`; spike README additionally lists `hydra-core`, `boto3`,
  `torchvision`.  `diffusers` and `loguru` are **not** in the `fme` conda
  env today — distillation tests cannot currently run without stubs.
- ACE-side extensions live in `fme/downscaling/distillation/` (e.g.
  `AceEDMNoiseSchedule` adds a `"loguniform"` time distribution).  Policy:
  never patch the FastGen tree; subclass/adapt in our package.

**Current spike surface to be replaced:**

- Entry point: `python -m fme.downscaling.distillation.fastgen_train
  --config <spike>.py --teacher-checkpoint|--teacher-moe-checkpoint ...
  --data-yaml ... [--val-dataset ... --val-data-yaml ...]
  [- fastgen.key=value ...]` (the `-` remainder is FastGen's
  `override_config_with_opts` convention).
- Method configs: `configs/{sft,fdistill_kl,scm,dmd2_baseline}_spike.py`,
  Python modules exposing `create_config()`, parameterized by env vars read
  at import time: `ACE_TEACHER_CKPT`, `ACE_TEACHER_MOE_CKPT`, `ACE_C_OUT`,
  `ACE_H_FINE`, `ACE_W_FINE`, `ACE_STUDENT_STEPS`, `ACE_NOISE_DIST`,
  `ACE_SIGMA_MIN`, `ACE_SIGMA_MAX`.
- Submission: `configs/experiments/2026-05-18-distillation-with-val/run.sh`
  (gantry/Beaker), which hardcodes per-teacher datasets, env vars, and
  `--teacher-num-steps` in shell branches.

**Known teacher parameter sets** (see `../ARCHITECTURE.md` for the table):
single-model CONUS (1 channel, lognormal(−1.2, 1.8), σ∈[0.002, 150],
15 steps) vs. multivariate MoE (5 channels, loguniform, σ∈[0.005, 200],
18 steps).
