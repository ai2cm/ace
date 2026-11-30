"""Submit the 1deg FM v3 training jobs (create_fm_1deg_v3_jobs.py configs).

Each config is submitted via run-ace-train.sh with N_GPUS=8 and
SHARED_MEMORY=400GiB, as submit_fm_1deg_jobs.py does, into the wandb group
ace2-fm-1deg-v3-2026-12-01. Job names follow
submit_fm_jobs.config_to_job_name: ace-train-config-1deg-<stem>.yaml ->
ace2-fm-1deg-<stem>.

The default clusters are ai2/jupiter and ai2/titan (not ai2/saturn, see
submit_fm_1deg_jobs.py). Beaker priority defaults to `normal`.

Real submissions need the configs committed and pushed (gantry clones HEAD);
--dry-run skips that check and prints the commands without submitting.

Usage:
    python submit_fm_1deg_v3_jobs.py [--arch {nc-sfno-v3,nc-swin-v2.2-v3} ...]
                                     [--seed N ...] [--dry-run]
                                     [--skip-if-in-beaker] [--exclude-job NAME ...]
                                     [--beaker-workspace ...] [--beaker-cluster ...]
                                     [--beaker-priority ...]
"""

import argparse

from _submit_common import (
    add_beaker_args,
    check_configs_at_head,
    drop_jobs_in_beaker,
    submit_job,
)
from create_fm_1deg_v3_jobs import ARCHS, N_GPUS, SEEDS, WANDB_GROUP, runs
from submit_fm_1deg_jobs import BEAKER_CLUSTERS, SHARED_MEMORY
from submit_fm_1deg_jobs import N_GPUS as N_GPUS_1DEG
from submit_fm_jobs import (
    BEAKER_PRIORITY,
    BEAKER_WORKSPACE,
    EXP_DIR,
    RUN_CONFIGS_DIR,
    RUN_SCRIPT,
    WANDB_PREFIX,
    WANDB_PROJECT,
    config_to_job_name,
)

assert int(N_GPUS_1DEG) == N_GPUS  # the generator's iterations per epoch
# Narrow Beaker --text filters, one per arch, matching the job names.
LIST_TEXTS = [f"{WANDB_PREFIX}1deg-{arch}-" for arch in ARCHS]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--arch", nargs="+", choices=ARCHS, default=list(ARCHS))
    parser.add_argument(
        "--seed", nargs="+", type=int, choices=SEEDS, default=list(SEEDS)
    )
    add_beaker_args(
        parser,
        default_workspace=BEAKER_WORKSPACE,
        default_cluster=list(BEAKER_CLUSTERS),
        default_priority=BEAKER_PRIORITY,
    )
    args = parser.parse_args()

    selected = runs(tuple(args.arch), tuple(args.seed))
    for run in selected:
        assert config_to_job_name(run.config_name) == run.job_name
    names = [run.config_name for run in selected]
    missing = [name for name in names if not (RUN_CONFIGS_DIR / name).exists()]
    if missing:
        raise SystemExit(
            "Configs not generated (create_fm_1deg_v3_jobs.py):\n  "
            + "\n  ".join(missing)
        )
    configs = drop_jobs_in_beaker(names, config_to_job_name, args, LIST_TEXTS)
    if configs and not args.dry_run:
        check_configs_at_head([RUN_CONFIGS_DIR / name for name in configs])
    rel_dir = RUN_CONFIGS_DIR.relative_to(EXP_DIR)
    env = {"N_GPUS": str(N_GPUS), "SHARED_MEMORY": SHARED_MEMORY}
    if args.dry_run:
        print("env:", " ".join(f"{key}={value}" for key, value in env.items()))
        print(f"clusters: {' '.join(args.beaker_cluster)}")
    for config_filename in configs:
        submit_job(
            RUN_SCRIPT,
            [
                f"{rel_dir}/{config_filename}",
                config_to_job_name(config_filename),
                WANDB_GROUP,
            ],
            wandb_project=WANDB_PROJECT,
            args=args,
            cwd=EXP_DIR,
            extra_env=env,
        )


if __name__ == "__main__":
    main()
