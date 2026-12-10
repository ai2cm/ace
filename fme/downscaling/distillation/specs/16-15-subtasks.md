# Subtasks for specs 15 and 16 (parallel agent work)

> Written 2026-12-03. Breaks spec 16 (FastGen v0.2.0 update) and spec 15
> (mid-magnitude density metric) into briefs that separate agents can run in
> parallel. Scope is the **single-model teacher** (PRATEsfc): the MoE paths must
> keep working as they do today, but new options do not need to support MoE.

## Dependency graph

```
T1 FastGen bump ──┬── T2 W&B media patch ──┐
                  │                        ├── T4 smoke + resume on Beaker
                  └── T3 discriminator API ┘
T5 density metric (independent, start now)
```

Start **T1** and **T5** together. Start **T2** and **T3** once T1 is pushed.
**T4** needs T1–T3 and a rebuilt image.

## Rules for every subtask

- Base branch: `agent/andrep/fastgen-distill-merge-main`. Work on the branch
  named in the subtask (dependent tasks branch off their parent's branch) and
  push it. Do not merge; the user merges into `experiment/fastgen-distill`.
- Read `../ARCHITECTURE.md`, `../README.md` (install steps) and the parent spec
  first. Repo conventions are in `AGENTS.md`.
- Environment: conda env `fme` (`~/miniforge3`). Distillation tests run with
  `PYTHONPATH=$PWD/FastGen python -m pytest fme/downscaling/distillation`;
  98 pass on v0.1.0 as of 2026-12-03. Run pre-commit on changed files.
- Stay inside the files the subtask owns, so parallel branches merge cleanly.
  If you must touch another task's area, keep the change minimal and say so in
  the commit message.
- There is no Docker on the agent VM, so you cannot rebuild the image. Beaker
  jobs go through the gantry proxy (`/etc/claude-code/CLAUDE.md`); use
  `--priority normal`.

---

## T1 — Bump FastGen to v0.2.0 and fix imports

**Branch:** `agent/andrep/fastgen-v020-bump` · **Parent spec:** 16

**Owns:** the `FastGen` submodule pointer; FastGen import lines in
`fastgen_train.py` (`main()`, ~590-599) and any other `from fastgen…` imports;
`../README.md` install section; "FastGen facts" in `README.md` of this folder;
`ARCHITECTURE.md` version notes.

1. Check out tag `v0.2.0` in `FastGen/` (or a later upstream commit if its
   changes are reviewed and needed; record which and why).
2. Fix the moved symbols: `set_env_vars` → `fastgen.utils.env`; `clean_up`,
   `synchronize` → `fastgen.utils.distributed.collectives`. Grep for every
   `fastgen` import in `fme/downscaling/distillation/` and check each one.
3. `fastgen.callbacks.wandb.to_wandb` no longer exists. Make the media patch in
   `fastgen_train.py` (~583-610) skip itself, with a logged warning, when
   `to_wandb` is missing, so training does not crash. The real fix is T2.
4. Update the fme env to v0.2.0's dependencies (`diffusers==0.40.0`,
   `transformers==5.15.0`, `torchao==0.16.0`, torch kept at 2.10.0, never
   `numpy<2`). Check whether `transformers` 5.x still caps `huggingface-hub<1.0`;
   if not, collapse the README's two-step install into one. Update the README
   command to what you verified.
5. Check whether `fastgen/third_party/annotators/__init__.py` is still needed
   for `uv pip install` (Dockerfile `distillation` stage) and update the
   Dockerfile comment or step to match.

**Done when:** all distillation tests pass on v0.2.0 (fix test breakage caused
by the bump; report any test you had to change and why), and the README
install command works from a clean `uv pip install` in the fme env.

---

## T2 — Port the W&B media patch to the new WandbCallback

**Branch:** `agent/andrep/fastgen-v020-wandb` (from T1) · **Parent spec:** 16

**Owns:** the W&B patch block in `fastgen_train.py` (~583-610) and its tests.

ACE outputs have C != 3 channels. v0.1.0's `to_wandb` asserted C == 3, so we
patched it to render each output channel as its own
per-channel-normalized grayscale panel. v0.2.0 rewrote
`fastgen/callbacks/wandb.py` (`WandbCallback`, `MediaEntry`, `LogModule`).

1. Read the new callback and find where sample tensors become W&B media.
2. If it already handles non-RGB tensors, delete our patch. Otherwise patch the
   narrowest new hook point, keeping the old behaviour (one grayscale panel per channel).
3. Add a unit test that feeds a (B, C=4, H, W) tensor through the media path
   without a W&B run (mock the logger) and checks it produces an image.

**Done when:** the test passes, and T1's skip-with-warning is removed.

---

## T3 — Single-model multi-level discriminator API

**Branch:** `agent/andrep/disc-feature-res` (from T1) · **Parent specs:** 16
(step 5), 12 (supersedes its Task A subclass)

**Owns:** discriminator setup in `fastgen_train.py` (section "3c", ~732-763) and
its CLI argument (~378-391); a new helper module or function plus tests;
`configs/experiments/2026-05-18-distillation-with-val/run.sh` option parsing.

Background: the discriminator is a set of conv heads on the frozen teacher's
encoder features, captured with forward hooks
(`fastgen_teacher.py`, `_capture_encoder_features`). The level is chosen today by
`--disc-feature-depth N`, an offset from the bottleneck, so N means different
resolutions for different teachers (PRATEsfc teacher: 7 levels, 8² bottleneck,
so N=1,2,3 → 16², 32², 64²). `AceDiffusionTeacher.encoder_feature_info()`
returns `(block_key, out_channels, resolution)` per level, finest to coarsest.
v0.2.0 `Discriminator_EDM` accepts `in_channels` as one int per entry in
`all_res`, so levels with different channel counts work without a subclass.

1. Add `--disc-feature-res`, a comma-separated list of encoder resolutions
   (e.g. `32,64`), defaulting to `$ACE_DISC_FEATURE_RES`. Put the mapping in a
   pure function, e.g.
   `resolve_discriminator_taps(enc_info, resolutions) -> (feature_indices, in_channels_per_level)`,
   which raises a `ValueError` naming the available resolutions when a requested
   one does not exist or is duplicated.
2. Build `Discriminator_EDM(feature_indices=..., all_res=..., in_channels=[...])`
   with per-level channels. Log the resolved levels, resolutions and channels.
3. `--disc-feature-res` and `--disc-feature-depth` are mutually exclusive.
   When neither is given, behaviour is unchanged (bottleneck only). With an MoE
   teacher, `--disc-feature-res` raises a clear "single-model teacher only"
   error; `--disc-feature-depth` keeps working there.
4. `run.sh`: add `--disc-feature-res <list>` passing `ACE_DISC_FEATURE_RES`,
   and document it in the usage header.
5. Tests: the pure function (valid, missing, duplicate, ordering); and a
   construction test with a small SongUNet teacher (see the builders in
   `test_teacher.py`) that runs one discriminator forward pass over two levels
   with different channel counts.

**Done when:** tests pass, and `run.sh fdistill --disc-feature-res 32,64 --dry-run`
(run from a checkout of an `agent/andrep/...` branch) shows the env var.

---

## T4 — Verify runtime patches, training and resume on Beaker

**Branch:** `agent/andrep/fastgen-v020-verify` (from T1 with T2 and T3 merged in)
· **Parent spec:** 16 (step 4)

**Blocked on:** a distillation image built from the T1 Dockerfile. Ask the user
to run `make build_distillation_image` and update
`latest_distillation_image.txt`. Do not try to build it on the VM.

1. Re-read each runtime patch listed in `ARCHITECTURE.md` ("Runtime patches in
   `fastgen_train.py`") and the `_copy_ace_teacher` deepcopy factory against
   v0.2.0's rewritten `checkpointer.py`, `autoresume.py`, `distributed/ddp.py`
   and `lr_scheduler.py`. Fix or delete patches that no longer apply.
2. Submit a short single-GPU f-distill smoke job (a few hundred steps, validation
   on, `--disc-feature-res` with two levels) on `ai2/titan` via `run.sh`, with
   `--priority normal`. Check it trains, validates, logs media and writes
   `best_student.ckpt`.
3. Submit a 2-GPU job, stop it after its first FastGen checkpoint
   (`gantry stop`), then `gantry resume` it; confirm it continues from that
   checkpoint, not from step 0.

**Done when:** both jobs behave as above. Report job IDs and W&B links, and any
patch that changed.

**Status (2026-12-09): done** on image `andrep/fme-distillation-28ddb0b01`
(the first v0.2.0 image failed on import: FastGen's `numpy<2.0.0` pin had
downgraded numpy under pandas 3; fixed in `docker/Dockerfile`). No runtime
patch needed changing.
- Smoke, 1 GPU, `--disc-feature-res 32,64`: Beaker `01M9EB0CZ8QJAF999BBYHVKM5W`,
  W&B `ai2cm/fastgen/gfd29j0q`. Trained, validated (728 batches), logged media,
  wrote `best_student{,_tail,_spec}.ckpt`; step-130 CRPS 0.1118.
- Stop/resume, 2 GPUs: Beaker `01M9E5X78K7Q5A1CM6ZQXW9QG4`, W&B
  `ai2cm/fastgen/wnblhwzq`. Stopped after step-130 validation and resumed with
  `gantry resume`: loaded `checkpoints/0000130.pth` from `AGENT_OUTPUT_DIR`,
  `iter_start: 130`, reused the W&B run, and later validations compared
  against the restored step-130 bests. Ran to 520.
- Launch with `run.sh --ngpu N --fastgen-opt trainer.max_iter=...` for short
  checks.

---

## T5 — Mid-magnitude density metric in validation

**Branch:** `agent/andrep/density-band-metric` · **Parent spec:** 15
(read it first; it has the motivation and numbers)

**Owns:** `best_student_callback.py` and `test_best_student_callback.py`; the
callback's construction call in `fastgen_train.py` and one CLI flag there; one
`run.sh` option. Independent of FastGen's version: base it on
`agent/andrep/fastgen-distill-merge-main`.

The callback already accumulates fixed-edge `hist_student` / `hist_target` per
variable with `torch.histc` over `_tail_hist_ranges` (PRATEsfc: 0–0.1 kg/m²/s,
`tail_hist_bins=10000`, ~0.86 mm/day per bin), and reduces them across ranks
before computing tail quantiles.

1. Add a `density_bands` constructor argument (per variable, physical units with
   a unit scale; PRATEsfc default `[(50, 100), (100, 200), (200, 300),
   (300, 400), (400, 600)]` mm/day, matching `DEFAULT_BANDS` in
   `scripts/downscaling/diagnose_eval_histogram_spectrum.py`). Validate at
   construction that every band is inside the histogram range and spans several
   bins.
2. From the reduced histograms, log `val/density_<lo>_<hi>_<var>` (student mass
   fraction / teacher mass fraction) and `val/density_dev_<var>` (mean |log
   ratio| over bands). Handle bands with no teacher mass explicitly: log NaN and
   leave them out of `density_dev`, with a one-time warning.
3. Optional, off by default: a flag (`--density-selector`, env
   `ACE_DENSITY_SELECTOR`, plus a `run.sh` option) that adds a
   `best_student_density.ckpt` selector (argmin of the rolling median of
   `density_dev` for PRATEsfc, window `--spec-patience-window`; changed from
   the raw value on 2026-12-09 because the sparse upper bands are noisy),
   modelled on the existing `best_student_spec.ckpt` selector. Do not fold it
   into the combined tail+spectral candidate rule. With the flag off, existing
   selectors and saved files are unchanged.
4. Tests: synthetic histograms with known band ratios (including an empty
   teacher band); the new selector saves on improvement only; nothing new is
   saved when the flag is off.

**Done when:** tests pass, including a mocked check that `_log_to_wandb` puts
the new keys in its payload (no such test exists yet; add one). A regression check against the diagnostic script
on a real eval is deferred to the first sweep run.

---

## T6 — Evaluate sweep students through the gantry proxy

**Branch:** `agent/andrep/distilled-eval-proxy` · Added 2026-12-09 from review.

Since training outputs moved to `AGENT_OUTPUT_DIR`
(`/climate-default/agents/<owner>/<experiment>/<project>/<group>/<name>/student_checkpoints/`),
nothing reads student checkpoints from a Beaker results dataset any more.

1. Port `configs/experiments/2026-05-20-distilled-model-eval/run.sh` to the
   proxy: drop `--workspace`, `--budget`, `--preemptible`, `urgent`,
   `--dataset-secret` and `beaker account whoami`; use `--priority normal`
   and `--min-runtime`, as `2026-05-18-distillation-with-val/run.sh` does.
2. Take a Weka student checkpoint path (for example `--student-ckpt
   /climate-default/agents/...`) instead of hardcoded dataset IDs, and put it
   on the command line or in a config the command names so the proxy mounts
   it. The evaluator configs currently hardcode `/checkpoints/...`.
3. Same for `--frozen-lo` in the training launcher (expert-1 hi_cascade):
   accept a Weka path.
4. Decide `_CheckpointPruner(max_to_keep=20)` for runs on shared Weka (each
   FastGen `.pth` holds student, fake score, discriminator and optimizers).

**Done when:** a dry-run of the eval launcher for one sweep run mounts its
student checkpoint folder, and one eval job completes.

**Status (2026-12-10): done.**
- The eval launcher has a `student` mode. `--student-ckpt` takes either
  `<dataset>:<path in dataset>`, such as a training job's results dataset
  (mounted at `/student`), or a `/climate-default/...` path, which the proxy
  mounts because it is on the command line. The path reaches the evaluator as
  `--override model.checkpoint_path=...`. `--steps` overrides the generation
  steps.
- `--frozen-lo` in the training launcher accepts a Weka folder or a dataset
  ID.
- The pruner keeps 5 raw `.pth` files by default, configurable with
  `--keep-checkpoints` or `$ACE_KEEP_CHECKPOINTS`.
- Eval job: Beaker `01M9EJADKD30HRXTT87TRDTS6A`, exit 0, W&B
  `ai2cm/andrep-downscaling/runs/gi8klgxg`. It scored the T4 resume run's
  `best_student_tail.ckpt` with 2 steps on CONUS 2023. PRATEsfc results:
  - relative CRPS vs bicubic 0.732
  - 99.99th-percentile prediction/target 0.902
  - spectrum mean |norm bias| 0.680

  These numbers check the pipeline only. That run trained for 520 steps.
