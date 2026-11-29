# UFS GEFSv13 Replay Ocean Pipeline

xarray-beam pipeline for processing the NOAA UFS GEFSv13 replay ocean (MOM6)
and atmosphere (FV3) dataset into a training-ready zarr store for SamudrACE.

This pipeline follows the same runner/infrastructure pattern as `scripts/era5/`.

## Data Sources

| Component | URL | Resolution | Frequency |
|-----------|-----|------------|-----------|
| MOM6 ocean | `gs://noaa-ufs-gefsv13replay/ufs-hr1/0.25-degree/06h-freq/zarr/mom6.zarr` | 0.25° | 6-hourly |
| FV3 atmosphere | `gs://noaa-ufs-gefsv13replay/ufs-hr1/0.25-degree/03h-freq/zarr/fv3.zarr` | 0.25° | 3-hourly |

## Pipeline Steps

The ocean and atmosphere are processed in two independent Beam streams
(mirroring the multi-stream setup of `scripts/era5/`) that write to the same
output zarr store.  The 3-hourly atmosphere times are validated up front to
exactly interleave the 6-hourly ocean times, so the streams align purely by
integer chunk offsets — no per-chunk time matching is needed.

The pipeline always emits data at the ocean model's native 6-hourly cadence —
no time coarsening happens here.  Coarser products (daily, 5-day, etc.) are
produced downstream from this raw output by
[`scripts/data_process/time_coarsen.py`](../data_process/time_coarsen.py), a
separate, much cheaper post-processing step (plain zarr region writes, no
regridding) — see "Downstream time coarsening" below.

Ocean stream (6-hourly MOM6 chunks):

1. Thickness-weighted (`ho`) vertical coarsening (75 → 19 levels) at
   native horizontal resolution, splitting 3-D fields into per-level 2-D
   variables — done before horizontal regridding since thickness-weighted
   vertical averaging and horizontal regridding don't commute, matching
   the CM4 convention (and cheaper, since only 19 levels then need to go
   through the regridder instead of 75). The 19 bands are chosen so that
   each band's bottom is the native MOM6 interface nearest to the
   corresponding CM4 interface (5, 15, 30, ... 5500 m; the last band ends
   at the native bottom, 6004 m), so `thetao_k` means the same depth band
   in the UFS and CM4 training sets; `idepth_*` are the true band
   interfaces, reconstructed from the store's layer-centre coordinate.
   (Stores produced before 2026-10-02 used shallower bands and wrote
   layer centres as interfaces; see the git history.)
2. Regrid to Gaussian grid (F90 = 1°) via xESMF
3. Derive additional variables (sst, ssu/ssv, wfo, hfds, etc.)
4. Insert NaN on land, nearest-neighbour fill residual coastal NaN

Atmosphere stream (3-hourly FV3 chunks):

1. Derive frozen precipitation rate from bucket accumulations
2. Average 3-hourly fields to the 6-hourly ocean cadence, before
   regridding, to minimize how many timesteps pass through the regridder
3. Regrid to Gaussian grid via xESMF
4. Mask sea-ice variables to the ocean

## Sea surface height

`SSH` is MOM6's free-surface height as written (its global mean carries the
Boussinesq volume constraint, about -0.01 m in the replay). `zos` is CM4's
`sea_surface_height_above_geoid`: `SSH` minus its ocean-area-weighted global
mean at each time step, which is how MOM6 defines its own `zos` diagnostic.
Stores produced before 2026-10-06 wrote `SSH` under the name `zos`.

## Surface stress conventions

`eastward_surface_wind_stress` / `northward_surface_wind_stress` are the
atmosphere-side wind stresses from FV3's `uflx_ave` / `vflx_ave` (defined
over land as well; the same sign convention as CM4's fields of those names,
which is minus the stress on the sea water). `tauuo` / `tauvo` are MOM6's
ocean-side stresses (`taux` / `tauy`, NaN over land, ice-ocean stress under
ice), as in the CM4 ocean stores. Stores produced before 2026-10-06 carried
the MOM6 stresses under the atmosphere-side names, with the opposite sign to
CM4 and NaN over land.

## 4-degree product

`make ufs_replay_dataflow_four_degree` runs the same pipeline with
`--output_grid F22.5`, the Gaussian grid of the CM4 4-degree stores, so the
UFS and CM4 4-degree training sets share grid, mask convention and vertical
bands. `make ufs_replay_dataflow_both` produces the 1-degree and 4-degree
stores; `make coarsen_5day[_four_degree]` and
`make compute_stats[_four_degree]` follow.

## Downstream time coarsening

The pipeline always outputs raw 6-hourly data; producing a coarser product
(daily, 5-day, etc.) is a separate, much cheaper step (plain zarr region
writes, no xESMF regridding) run on that raw output, via
[`scripts/data_process/time_coarsen.py`](../data_process/time_coarsen.py)
(`make coarsen_daily`; config at
[`configs/ufs-replay-ocean-1deg-19level-daily.yaml`](../data_process/configs/ufs-replay-ocean-1deg-19level-daily.yaml)).

It's config-driven, and distinguishes ocean/sea-ice *state* variables
(per-level `thetao`/`so`/`uo`/`vo`, `sst`/`ssu`/`ssv`/`zos`, sea-ice
fraction/thickness), which are **snapshotted** (the last native timestep of
each day, not averaged), from atmosphere forcing and ocean surface flux
variables, which are **window-averaged** over the day — matching the
convention used by the SHiELD-family `time_coarsen` configs elsewhere in
`data_process`. This is the physically appropriate choice for training on
daily data: it preserves actual model states rather than smoothing them,
while still correctly time-integrating forcing. (A plain uniform mean over
every variable, with no state/forcing distinction, is also possible by
putting every time-varying variable in `window_names` and leaving
`snapshot_names` empty.)

Note the resulting time label: with any snapshot variables present (as in
our config), `time_coarsen.py` labels each day at 18Z (the snapshotted
state's own valid time), not the 09Z center-of-day label a pure mean — or
this pipeline's daily output before it was simplified to always emit raw
6-hourly data — would produce.

## Extending the record beyond NOAA's zarrs (1980-1993)

NOAA's analysis-ready zarrs start on 1994-01-01, but the raw per-cycle replay
files on `s3://noaa-ufs-gefsv13replay-pds` go back to 1980. `pipeline/raw_ingest.py`
turns those files into the same 6-hourly output as the main pipeline:

1. Each raw MOM6 file is put on the 0.25-degree Gaussian grid the way NOAA's
   `ufs2arco` did for `mom6.zarr` (`pipeline/tripolar.py`: conservative
   regridding from the true cell corners, velocities and stresses moved to
   tracer points and rotated to east/north). This matches the zarr to float
   precision on 1994 files.
2. The result goes through the main pipeline's own per-chunk functions, with
   the masks and fill indices of the 1994-2023 production run, so the output
   shares that store's grid, mask and variables.

The build has five steps. The first runs on Beaker (one CPU job per year,
about 20 GB each); the rest run on local disk through one script.

```bash
# 1. one job per year; each writes <YEAR>.zarr to its results dataset
for y in $(seq 1980 1993); do YEAR=$y ./launch-raw-ingest.sh; done
#    list "YEAR RESULTS_DATASET" in datasets/raw-ingest-1deg-1980-1993.txt

# 2-4. fetch the years, coarsen to 5-day, join with 1994-2023, build fractions
conda env create -f environment-raw-ingest.yaml && conda activate ufs-replay-raw-ingest
WORK=/path/with/350GB ./build-extended-record.sh

# 5. copy to GCS and weka (commands printed in the script header)
```

| Step | Code | Output |
|------|------|--------|
| Raw ingest | `pipeline/raw_ingest.py` | per-year 6-hourly zarr v3 stores |
| 5-day coarsening | `pipeline/raw_ingest_5day.py` | 5-day store 1980-01-09 .. 1993-12-31, windows in phase with the 1994-2023 store |
| Join | `pipeline/join_segments.py --cm4vars` | one 5-day store 1980-01-09 .. 2023-10-10 with the CM4 placeholder fields (`pipeline/cm4_fields.py`) |
| Fractions | `pipeline/build_coupled_fractions.py` | 6-hourly `land_fraction` / `sea_ice_fraction` / `ocean_fraction` 1980-2025 for coupling to ERA5 |

Stores built on 2026-11-29 with this code:

- `gs://vcm-ml-intermediate/ufs-replay-ocean-1deg-19level-5day/2026-11-29-ufs-replay-ocean-1deg-19level-1980-2023-cm4vars.zarr`
- `gs://vcm-ml-intermediate/2026-11-29-era5-1deg-6h-ufs-coupled-fractions-1980-2025.zarr`

Both are mirrored under `/climate-default/` with the same basename.

### Defects in the raw archive

- Some ocean files (days 9+ of 1985-01..11) are netCDF3 rather than
  netCDF4; the reader picks the engine from the file's magic bytes.
- A few FV3 surface (`bfg`) files are truncated. Each valid time exists in two
  cycle directories, and each of those has a `_prerechunk` twin, so the ingest
  tries the four copies in that order. A timestep that did not use the primary
  copy leaves a marker in `<YEAR>.zarr/.fallback/`. In 1980-1993 this happened
  for 20 timesteps of 1980 (one of them from a `_prerechunk` copy) and 2 of
  1992.
- A job that finds no usable copy lists the timestep in `.failed.json` and
  exits non-zero; `beaker experiment resume` retries only the missing
  timesteps.

### The 1993/1994 join is not continuous

The replay was run in segments and a new one starts on 1994-01-01. Across the
join the global-mean sea level steps by about 3 cm and temperature differs by
0.04-0.08 K rms beyond the ordinary 5-day change. `join_segments.py` prints
the size of the step. Do not train on windows that cross it: give the
training loader separate time subsets on each side, leaving out about a month
(the 1980-record configs exclude the stamps 1993-12-21 .. 1994-01-20). Note
that a loader subset bounds window start times, so the earlier subset must
stop one window length before the excluded period.

### Tests

```bash
cd pipeline && python -m pytest --rootdir . -c /dev/null \
    test_raw_ingest.py test_extension.py test_vertical_levels.py
```

## Quick Start

```bash
# Create local conda environment
make create_environment

# Local test run (DirectRunner)
make ufs_replay_direct_test_run

# Or run directly with Python
cd pipeline
python3 ufs-replay-pipeline.py \
    gs://vcm-ml-scratch/test.zarr \
    2023-12-01T06:00:00 \
    2023-12-31T18:00:00 \
    --output_grid F90 \
    --runner DirectRunner \
    --save_main_session
```

## Production Runs (Dataflow)

```bash
# Build and push Docker image
make build_dataflow push_dataflow

# Submit production job
make ufs_replay_dataflow

# Submit test job on Dataflow
make ufs_replay_dataflow_test_run
```

## Key CLI Options

| Flag | Default | Description |
|------|---------|-------------|
| `--output_grid` | `F90` | Gaussian grid spec (`F90`=1°, `F22.5`=4°) |
| `--process_time_chunksize` | `4` | Native 6-hourly ocean timesteps per Beam chunk |
| `--output_time_shardsize` | `360` | Times per zarr shard (~90 days at 6-hourly) |
| `--vertical_coarsening_indices` | built-in | JSON list of [start,end) pairs |

## Comparison with `scripts/era5/`

| Aspect | ERA5 | UFS Replay |
|--------|------|------------|
| Source | ARCO-ERA5 (0.25°) | NOAA UFS replay (0.25°) |
| Streams | 4 parallel (flux, surface, pressure, model) | 2 parallel (ocean, atmosphere) |
| Vertical | Pressure-weighted (137→8 layers) | Thickness-weighted (75→19 levels) |
| Time step | 6-hourly output | 6-hourly (native; coarsen downstream if needed) |
| Runner | Dataflow / DirectRunner | Dataflow / DirectRunner |
