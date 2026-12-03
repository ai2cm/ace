# 15 — Mid-magnitude precipitation density metric in validation

> **Status: proposed (2026-12-03).** Research/diagnostic spec, independent of the
> 01–12 refactor series. Needed before the GAN-level sweeps so that realism at
> moderate extremes is visible to logging, checkpoint selection and early stop.

## Problem

f-distill students redistribute precipitation mass from 50–200 mm/day into
200–600 mm/day: +25% at 200–300, +52% at 300–400 and +33% at 400–600, against
~2% for the teacher (`../experiments/LOG.md`, "why does f-distill over-produce
200–400 mm/day precip?"). The validation callback cannot see this. It logs CRPS,
`tail_99.99` / `tail_99.9999` quantile ratios and three PSD bands
(`best_student_callback.py`, `_log_to_wandb` payload), and a steeply decaying PDF
turns a 1.5× density excess into a small quantile shift: `tail_99.9999` read 0.995
on the affected run. The excess was found only offline with
`scripts/downscaling/diagnose_eval_histogram_spectrum.py`.

## Approach

The callback already accumulates fixed-edge histograms of student and teacher
values per variable (`hist_student` / `hist_target`, `torch.histc` over
`_tail_hist_ranges`; PRATEsfc defaults to (0, 0.1) kg/m²/s in
`tail_hist_bins=10000`, i.e. ~0.86 mm/day per bin) and reduces them across ranks
before computing tail quantiles. Because both sources share the same edges, band
mass fractions can be computed from these histograms with no extra pass over the
data, and without the bin-edge trap the diagnostic script works around
(evaluator histograms use per-source dynamic edges).

1. Add a `density_bands` argument (per variable, physical units, with a unit
   scale): default for PRATEsfc `[(50, 100), (100, 200), (200, 300), (300, 400),
   (400, 600)]` mm/day, matching `DEFAULT_BANDS` in the diagnostic script.
   Validate in `__post_init__`/constructor that the bands lie inside the histogram
   range and span at least a few bins each.
2. For each band, log `val/density_<lo>_<hi>_<var>` = student mass fraction /
   teacher mass fraction (1.0 is ideal), and a summary
   `val/density_dev_<var>` = mean |log ratio| over the bands. Use log ratios so
   a 2× excess and a 2× deficit count equally.
3. Optionally allow `density_dev` as a term in the combined selector, behind a
   flag that is off by default, so existing runs select checkpoints unchanged.

## Tests

- Unit test with synthetic student/teacher histograms where the band ratios are
  known exactly, including a band with no teacher mass (must not divide by zero;
  log NaN or skip with a warning, and say which).
- Regression check: on one saved eval, the callback's band ratios match the
  diagnostic script's within histogram-binning error.

## Out of scope

Explaining the excess (GAN vs step count vs the k≈95 spectral bump); that stays
the LOG research task. This spec only makes it measurable during training.
