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

## Results

Multi-GPU writes are correct for both zarr and netCDF, and 4 GPUs run the 1pctCO2 evaluation
3.4x faster than 1 GPU (2.7x faster than the production job).

### Speed

Durations in seconds from the `inference/*` log lines; all runs on H100s, no preemptions.

| run | experiment | total | forward | writer (GCS I/O) | aggregators | derived | speedup |
|---|---|---|---|---|---|---|---|
| `zarr-1gpu` | `01M9W4VYB4P4KMX2V6NJAQKCH7` | 20,162 | 8,945 | 9,029 (8,348) | 1,121 | 407 | 1.0x |
| `zarr-2gpu` | `01M9W4W3XCETYBVR0N26TA4BZK` | 9,431 | 4,443 | 3,458 (3,138) | 887 | 207 | 2.1x |
| `zarr-4gpu` | `01M9W4W9ENZSRH7EQW1NWEAJ0V` | 5,936 | 2,350 | 2,103 (1,944) | 1,007 | 104 | 3.4x |
| `netcdf-1gpu` | `01M9W4WF1294VK8KHX8HWV63M0` | 2,254 | 734 | 1,166 | | | 1.0x |
| `netcdf-4gpu` | `01M9W4WMZBJRH2DWA6XAP97M0H` | 723 | 177 | 401 | | | 3.1x |

- Forward steps and derived variables scale almost linearly (3.8x and 3.9x on 4 GPUs).
- Zarr writes scale with ranks, since each rank writes its own region (4.3x on 4 GPUs). GCS
  throughput varies between jobs: the same 1-GPU writes took 5,187 s of I/O in production and
  8,348 s here, so writer speedups are approximate.
- netCDF writes gather to the root rank and scale less (2.9x on 4 GPUs).
- Aggregators do not speed up (about 1,000 s at every GPU count) and are 17% of the 4-GPU run.

### Correctness

- Every zarr store has the same dims, coords and `init_time`s across 1, 2 and 4 GPUs, and every
  chunk is present.
- For each IC, the target data is bitwise identical across GPU counts: in the zarr `means_50d`
  (TMP2m, `surface_snow_amount_masked` and PRATEsfc on a subset of times) and in the netCDF
  `means_50d` (all 23 variables, all 3,650 days).
- In the dry runs, each sample's early forecast is closest to the target from its own
  `init_time` (RMSE 1.8-1.9 K vs 2.5-4.4 K against the other dates), so the predictions land in
  the right sample.
- `restart.nc` and `initial_condition.nc` hold all 4 samples, with the stepper state saved per
  rank.
- Predictions have no NaNs outside the target's, the samples are distinct, and the global-mean
  TMP2m of each sample agrees across runs within about 0.02 K. As expected, they are not
  identical across GPU counts, because the seed is offset by rank and the batch size differs.

Two differences do not affect values. The zarr sample shard size equals the per-rank sample
count (4, 2 or 1), so the store encoding differs by GPU count. netCDF and zarr targets differ by
float32 rounding (at most 4e-7 relative).
