# ERA5 snow treatment with the snow gain cap at inference

Reruns the `2026-09-25-ace2s-snow-ft-rollouts` ERA5 masked-naive holdout rollout with one change: the
snow gain cap (`snow_gain_cap_name: surface_snow_amount_masked`) added to the checkpoint's corrector
through `stepper_override`, so each day's gain in snow water equivalent is at most that day's frozen
precipitation. The question is whether the cap removes the ERA5 snow runaway (Andes, cold coastal
cells) without draining the snowpack elsewhere, which would make the existing checkpoint usable
without retraining.

## Run

| arm | checkpoint | baseline |
|---|---|---|
| era5-masked-naive-gain-cap | fine-tune result dataset `01M37GMA67V8201AN8NVASX7ZP`, `best_inference_ckpt.tar` (epoch 31) | `gs://vcm-ml-intermediate/2026-09-25-ace2s-snow-ft-rollouts/era5-masked-naive` (W&B `ge6hmq16`) |

The override repeats the checkpoint's stored corrector settings and adds only the cap. Members,
saved fields and aggregators are those of the baseline: eight five-year members starting 1 January
1998-2005 inside the 1998-2010 holdout. The baseline is not rerun; this branch includes about 130
more main commits than the baseline's code, which does not change how the snow statistics are
defined.

## Output

`gs://vcm-ml-intermediate/2026-12-02-era5-snow-gain-cap/era5-masked-naive-gain-cap/`

## Launch

```
cd configs/experiments/2026-12-02-era5-snow-gain-cap
./run-ace-evaluator.sh   # W&B group ace2s-snow-inline-metrics, beside the baseline rollout
```
