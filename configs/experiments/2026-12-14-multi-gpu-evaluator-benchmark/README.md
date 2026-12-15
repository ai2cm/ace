# Multi-GPU evaluator benchmark

Checks that data-parallel inference (`torchrun --nproc_per_node N -m fme.ace.evaluator`; see
"Multi-GPU inference" in `docs/advanced_inference.rst`) writes correct outputs, and measures its
speedup, on one of the slow, writer-heavy 1pctCO2 evaluations of
`configs/experiments/2026-12-03-ace25-snow-retrain`. Its inference and writer code matches main.

The model is `cm4-masked-naive-rs1-ep15-ft0` epoch 5 (`ema_ckpt_0005.tar` in
`01M91RKCW1ENJ24RJYS504X8HD`), whose production 1pctCO2 evaluation on 1 GPU took 15,792 s
(job `01M97KXHS832XKPW6K5HNWWSSX`): 8,268 s of forward steps, 5,912 s in the data writer
(5,187 s of it GCS writes), 842 s in aggregators and 410 s computing derived variables.

## Runs

Multi-GPU inference shards initial conditions across ranks and keeps each IC's ensemble members on
one rank, so the production 1 IC x 4 members becomes 4 ICs x 1 member, started on 0001-01-02,
-03, -04 and -05. The batch of 4 rollouts and the output size are unchanged, and each sample has
its own `init_time`, so every rank's region of a store can be checked against the source data.

| run | config | GPUs | length | writes to |
|---|---|---|---|---|
| `zarr-1gpu`, `zarr-2gpu`, `zarr-4gpu` | `1pctco2-zarr-evaluator.yaml` | 1, 2, 4 | 47,400 days | `gs://vcm-ml-intermediate/2026-12-14-multi-gpu-evaluator-benchmark/zarr-<N>gpu` |
| `netcdf-1gpu`, `netcdf-4gpu` | `1pctco2-netcdf-evaluator.yaml` | 1, 4 | 3,650 days | the job's `/results` |

The zarr runs keep the production writers (`daily_fields` and `means_50d`, both zarr): each rank
writes its own samples into the shared store. The netCDF runs write `means_50d` as netCDF, which
gathers all samples to the root rank, beside a two-variable `daily_fields` zarr; netCDF only
writes to a local directory, hence `/results` and the shorter run.

Launch with `./run.sh [filter]`; dry-run first with
`OVERRIDE="n_forward_steps=100" ./run.sh <filter>`.

## Checks

- Speed: the `inference/*` duration lines at the end of each job log, against the 1-GPU run.
- Store layout: identical dims, coords and `init_time`/`valid_time` across GPU counts, and every
  chunk present.
- Target data in `means_50d`: bitwise identical across GPU counts, and each sample matches the
  source store from its own `init_time`.
- Predictions: ranks offset the seed by rank, so they differ from the 1-GPU run; check that each
  sample is complete (the masked snow fields' NaNs only where the target's are), that samples are
  distinct, and that their statistics and the inline metrics agree with the 1-GPU run.
