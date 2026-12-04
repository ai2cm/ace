
# Change Log

https://github.com/ai2cm/full-model/compare/job_runner

## [Unreleased]

### Added

- CHANGELOG.md
- [FEAT] Changelog TODO automation
- `make jr_change`
- [FEAT] Add `--config-dir` arg to `{evaluate,inference}.sh` for shared eval
  configs
- [FEAT] Default `SHARED_MEM` of `N_GPUS` / `N_TOTAL_GPUS_ON_NODE` times 80% the
  node total RAM
- [FEAT] Validate job name <= 128 characters (beaker max)
- [FEAT] Launcher usage text prints its input file's header
- [FEAT] Training scripts create `experiments.txt` with its header if missing
- [FEAT] `{evaluate,inference}.sh --dry-run` validates each unique config and
  override set once, skipping repeats
- [FEAT] `pretraining.txt` columns `results_dataset_ocean` and
  `results_dataset_atmos` override the wandb-resolved results datasets in
  `coupled_train.sh`
- [FEAT] `experiments.txt` column `n_gpus` (last; blank = 1) runs
  `{evaluate,inference}.sh` jobs on that many GPUs, with `torchrun` when > 1;
  `inference.sh` rejects > 1 for `fme.coupled.inference`
- [FEAT] `evaluate.sh --lift-coupled-atmosphere`: score a coupled checkpoint's
  atmosphere with `fme.ace.evaluator`; the job first runs
  `bin/extract_component_from_coupled_ckpt.py --component atmosphere`
- [FEAT] `experiments.txt` column `segments` (last; blank = unsegmented) runs
  `inference.sh` jobs with `--segments N` and keeps gantry auto-resume, so a
  preempted job resumes at the first unfinished segment; `evaluate.sh` rejects
  it
- [FEAT] `evaluate.sh --lift-coupled-atmosphere` accepts a coupled
  `<experiment_dir>` (it exited non-zero before): the flag selects `fme.ace.*`
  whatever the path, and applies to every `run_<tag>` row of the file;
  launches without the flag are unchanged;
  `tests/test_evaluate_lift_coupled_atmosphere.sh`
- [FEAT] `bin/extract_component_from_coupled_ckpt.py` (from troya's
  `extract_{atmosphere,ocean}_from_coupled_ckpt.py`): lifts the atmosphere or
  ocean of a coupled checkpoint; keeps that component's EMA weights,
  re-indexed, so the evaluator applies them (`ckpt.tar` was scored with raw
  weights); never strips config keys, and exits naming the training git sha
  when the running fme cannot load the component; checks the result loads as
  `fme.ace.evaluator` loads it
- [FEAT] `evaluate.sh --dry-run` prints each job's command
- [FEAT] `{uncoupled,coupled}_{train,finetune}.sh --eval-config-dir <path>`:
  each submitted run gets one `wait_<tag>` row per `evaluator-config-<tag>.yaml`
  in `<path>` (training's experiment ID, `high` priority, `--min-runtime 8h`, 1
  GPU) and no `training` row; `tests/test_train_eval_config_dir.sh`
- [FEAT] `--eval-checkpoints <ckpt>[,<ckpt>...]` with `--eval-config-dir`: one
  `wait_<tag>` row per evaluator config and checkpoint (checkpoint in the
  `checkpoint` column, e.g. `ema_ckpt_0001`) instead of one
  `best_inference_ckpt` row per config; checkpoint names are `[A-Za-z0-9_.]`
  (no `-`, so that eval job names stay distinct per checkpoint)
- [FEAT] `--eval-priority <priority>` and `--eval-cluster <cluster>` with
  `--eval-config-dir`: set the `priority` and `cluster` columns of every
  `wait_<tag>` row (e.g. `urgent`, `titan`); priority is one of
  `low|normal|high|urgent`, cluster a `build_cluster_args` alias or a
  `node_caps.txt` cluster (`<name>` or `ai2/<name>`), checked before any
  submission; absent, rows keep `EVAL_WAIT_PRIORITY` and a blank cluster
- [FEAT] `pretraining.txt` `ocean_ckpt_type` / `atmos_ckpt_type` `none`
  (`RANDOM_INIT_CKPT_TYPE`): `coupled_train.sh` trains that component from
  random weights; its pretraining run still supplies the stepper config, but
  its checkpoint is not mounted and `stepper_training.<component>.parameter_init`
  is removed from the generated config;
  `tests/test_coupled_train_random_init.sh`

### Changed

- Blank `min_runtime` defaults to `DEFAULT_MIN_RUNTIME` (`8h`) on every
  launcher; training paths previously defaulted to `0`, which is backfill-only
- Input-file columns are defined once per file in `lib.sh` (`*_COLUMNS`);
  `parse_row` reads rows and `input_header` writes headers from them
- Training jobs write one NCCL debug log per host and process
  (`/results/nccl_debug.%h.%p.log`); `NCCL_DEBUG` and `NCCL_DEBUG_FILE` can be
  overridden from the launching environment
- Remove `set_default_stats()`
- Allow `--atmos_stats` and `--ocean_stats` to be used separately.
- CLUSTER can be now be set for eval jobs
- Add "a100" and "h100" as additional CLUSTER options
- Allow use of `StandaloneComponentCheckpointsConfig` in eval
- Update config creation scripts for changes in PRs [#814](https://github.com/ai2cm/ace/pull/814) and [#862](https://github.com/ai2cm/ace/pull/862)

### Fixed

- [ISSUE] `{evaluate,inference}.sh` chose `fme.coupled.*` for any `<experiment_dir>`
  containing `coupled`, including `.../uncoupled`; now only when a path component
  starts with `coupled`.
- [ISSUE] `{evaluate,inference,resume}.sh <experiment_dir> <config_subdirectory>`
  chose `fme.ace.*` when only `<config_subdirectory>` starts with `coupled` (e.g.
  `evaluate.sh configs/experiments/<name> coupled_<tag>`), so coupled configs
  failed `fme.ace.validate_config`; all three now apply the path-component rule
  to `<experiment_dir>/<config_subdirectory>`;
  `tests/test_{evaluate,inference_resume}_coupled_config_subdir.sh`
- [ISSUE] `resume.sh` chose `fme.coupled.train` for any `<experiment_dir>`
  containing `coupled`; now the same path-component rule as `{evaluate,inference}.sh`.
- [ISSUE] `inference.sh --dry-run` printed an empty `FME Module`.
- [ISSUE] `init_exper.sh` populates wrong dataset for `<COUPLED_ATMOS_ZARR>` in uncoupled atmosphere config.
- [ISSUE] `init_exper.sh` populates top-level `n_forward_steps` with inference value
- [ISSUE] Use `ocean` as sub-directory of `--coupled_stats`.
- [ISSUE] Use `*=n` rather than `*=` in `create_coupled_finetune_config.sh`.
- [ISSUE] `create_coupled_train_config.sh` used the BSD-only `sed -i ''` form for
  the ocean stats rewrite, so every coupled submission from a Linux host aborted
  with `sed: can't read s/statsdata/ocean_stats/g: No such file or directory`.
  Now uses the portable `-i.bak` form already used for the atmosphere rewrite
  two lines above.
- [ISSUE] `create_input_txt_files()` wrote a 10-column `experiments.txt` header,
  but `evaluate.sh` and `inference.sh` read 14 fields — `cluster`,
  `ocean_results_dataset`, `atmos_results_dataset`, `shared_mem`. Coupled
  evaluation silently skipped the component checkpoint mounts and fell back to
  an empty cluster and shared memory. Header corrected in all three template
  branches, and in README.md.
- [ISSUE] Catch failed beaker submission and avoid adding rows with empty
  experiment ID in `experiments.txt`
- [ISSUE] Input-file headers, blank lines, and `#` comments are no longer
  counted as skipped jobs in the `--dry-run` summary.
- [ISSUE] `init_exper.sh` wrote a `resuming.txt` header without the `config`
  column that `resume.sh` reads.

## [0.0.1] - 2025-11-06

### Added

- job_runner

### Changed

- Blank `min_runtime` defaults to `DEFAULT_MIN_RUNTIME` (`8h`) on every
  launcher; training paths previously defaulted to `0`, which is backfill-only
- job_runner

### Fixed

- job_runner

## Releases

[unreleased]: https://github.com/ai2cm/full-model/compare/ee9a4d2..job_runner
[0.0.1] https://github.com/ai2cm/full-model/tree/ee9a4d2d3cc735027163fe56ae14c403c975484d

## TODO

- [REFACTOR] Nest config templates in `config_templates/{atmos,ocean,coupled,uncoupled}/` directories
- [REFACTOR] Move scripts to `lib/` directory
- [REFACTOR] Simplify README.md
- [FEAT] wandb project configurability
- [FEAT] Manage stats datasets in datasets.yaml
- [FEAT] Allow arbitrary config templates
- [FEAT] Interactive `init_exper.sh` + `make jr_init_exper`
- [FEAT] Slurm awareness
- [ISSUE] `init_exper.sh` populates top-level `n_coupled_steps` with inference value
- [ISSUE] Don't commit if gantry fails.
- [CHORE] Automate porting of experiment-branch-to-job_runner-branch updates
- [ISSUE] `make jr_changelog` doesn't properly handle insertion after multi-line
  items
- [FEAT] `train.sh` and `finetune.sh` with `--coupled` flag
- [FEAT] Keyword-based job specification in `*.txt` files
- [FEAT] Automated `run_` to `ran_` in `experiments.txt`
