# 14 — Retrain the PRATEsfc-only teacher

> **Status: proposed (2026-12-03). Blocked on the training configuration**, which
> the user will provide (it carries over updates from the team's recent paper).
> Prerequisite for the GAN-level sweeps: every distillation baseline is measured
> against this teacher.

## Why

- **Upsampling changed on main.** `DiffusionModelConfig.upsampling`
  (`fme/downscaling/models.py`, `UpsamplingConfig`) now defaults to bicubic with
  `align_corners=False`. The current teacher
  (`01KNM6H3JB1ZNS76HX17AAZRF7:checkpoints/best_histogram_tail.ckpt`) has no
  `upsampling` field, so it loads with the legacy setting (`align_corners=True`),
  which main documents as producing larger offset errors when the generated
  domain differs from the training patch. Retraining moves the teacher, and every
  student distilled from it, to the new default.
- **Recent paper updates** to the teacher recipe (details in the configuration).
- The user plans to retrain rather than keep earlier distillation models, so
  checkpoint compatibility with the old students is not a constraint.

## Scope

1. **Train the teacher** from the configuration the user provides. Record in the
   config (not just the default) `model.upsampling` so the choice is explicit, and
   note the training noise distribution, `sigma_min`/`sigma_max` and generation
   step count. The distillation spike reads these as `ACE_*` env vars until spec
   02 lands, so they must be known.
2. **Regenerate the teacher validation zarr** that replaces
   `/climate-default/2026-04-29-distillation-teacher-val-dataset/conus_val_2023.zarr`
   with `generate_val_dataset.py`, written to a new dated folder (do not overwrite
   the old one).
3. **Update the launcher** (`configs/experiments/2026-05-18-distillation-with-val/run.sh`,
   default single-model branch): `TEACHER_DATASET`, `TEACHER_CKPT_FLAG`,
   `VAL_DATASET`, `TEACHER_NUM_STEPS`, and `TEACHER_ENV_FLAGS` if the noise
   schedule differs from the spike defaults (lognormal(−1.2, 1.8) on
   [0.002, 150]).
4. **Rebuild the distillation image** if needed. `latest_distillation_image.txt`
   (`andrep/fme-distillation-ab5c5e1d3`) predates the main merge, and jobs install
   the repo with `pip install --no-deps .`, so any dependency main added must
   already be in the image.
5. **Re-establish baselines** on the new teacher before the GAN sweep: the teacher's
   own 1-GPU CONUS eval (histogram bands and PSD with
   `scripts/downscaling/diagnose_eval_histogram_spectrum.py`), one GAN-only
   f-distill run and one spectral-loss run. Old July numbers are not comparable.

## Acceptance

- New teacher checkpoint and validation zarr exist on Weka, with their paths and
  run IDs in `../experiments/LOG.md`.
- `run.sh fdistill --dry-run` resolves to the new teacher and validation data.
- Baseline runs logged, with the teacher's band mass fractions within the ~2%
  the old teacher achieved over 100–600 mm/day (or the difference explained).
