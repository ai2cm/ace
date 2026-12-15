#!/bin/bash
# Tests coupled_train.sh with pretraining.txt {ocean,atmos}_ckpt_type `none` (random init):
# that component's checkpoint is not mounted and its parameter_init is removed from the
# generated config. Runs the real script in a throwaway git repo with a bare origin;
# gantry, beaker and python are stubs, so nothing is launched.
# Usage: bash job_runner/tests/test_coupled_train_random_init.sh
# JOB_RUNNER_SRC=<dir> tests another copy of job_runner/.
# Needs yq >= 4 that can read $TMPDIR (a snap-confined yq cannot read /tmp: set TMPDIR
# to a directory under $HOME).

set -u

JOB_RUNNER_SRC="${JOB_RUNNER_SRC:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
FAILURES=0

fail() {
    echo "FAIL: $*"
    FAILURES=$((FAILURES + 1))
}

pass() {
    echo "ok: $*"
}

mkdir -p "$WORK/bin"
cat >"$WORK/bin/gantry" <<EOF
#!/bin/bash
printf '%s\n' "\$@" >"$WORK/gantry_args"
echo "Experiment submitted, see progress at https://beaker.org/ex/01TESTTRAININGEXPERIMENT"
EOF
cat >"$WORK/bin/beaker" <<'EOF'
#!/bin/bash
if [[ "$1 $2" == "account whoami" ]]; then
    echo '[{"name": "tester"}]'
fi
EOF
cat >"$WORK/bin/python" <<'EOF'
#!/bin/bash
exit 0
EOF
chmod +x "$WORK/bin/"*
export PATH="$WORK/bin:$PATH"

# Fresh repo + bare origin with one pretraining.txt row; prints the repo path
# Args: NAME OCEAN_CKPT ATMOS_CKPT
new_repo() {
    local NAME="$1" OCEAN_CKPT="$2" ATMOS_CKPT="$3"
    local REPO="$WORK/$NAME"
    git init -q --bare "$WORK/$NAME-origin.git"
    git init -q -b main "$REPO"
    git -C "$REPO" config user.email test@example.com
    git -C "$REPO" config user.name test
    git -C "$REPO" remote add origin "$WORK/$NAME-origin.git"

    cp -r "$JOB_RUNNER_SRC" "$REPO/job_runner"
    cat >"$REPO/job_runner/create_coupled_train_config.sh" <<'EOF'
#!/bin/bash
cp "$3" "$4"
EOF
    echo image >"$REPO/latest_deps_only_image.txt"

    local DIR="$REPO/exper/coupled/cfg"
    mkdir -p "$DIR"
    cat >"$DIR/train-config-template.yaml" <<'EOF'
stepper_training:
  n_ensemble: 2
  ocean:
    parameter_init:
      weights_path: /ocean_ckpt.tar
    n_steps: 4
  atmosphere:
    parameter_init:
      weights_path: /atmos_ckpt.tar
    n_steps: 1
EOF
    echo "group|tag|ocean_project|ocean_wandb_id|ocean_ckpt_type|atmos_project|atmos_wandb_id|atmos_ckpt_type|skip_or_train|priority|cluster|n_gpus|shared_mem|retries|workspace|override|min_runtime|results_dataset_ocean|results_dataset_atmos
C1|rs0|p|w|${OCEAN_CKPT}|p|w|${ATMOS_CKPT}|train|normal||8|100GiB|||||01OCEANDS|01ATMOSDS" >"$DIR/pretraining.txt"

    git -C "$REPO" add -A
    git -C "$REPO" commit -qm init
    git -C "$REPO" push -q origin main 2>/dev/null
    echo "$REPO"
}

# Args: NAME OCEAN_CKPT ATMOS_CKPT EXPECTED_MOUNTS EXPECTED_INIT_PATHS
# EXPECTED_MOUNTS: the gantry --dataset values for checkpoints, one per line, in order
# EXPECTED_INIT_PATHS: the generated config's parameter_init weights paths (ocean, atmosphere)
check_case() {
    local NAME="$1" OCEAN_CKPT="$2" ATMOS_CKPT="$3" EXPECTED_MOUNTS="$4" EXPECTED_INIT_PATHS="$5"
    local REPO
    REPO=$(new_repo "$NAME" "$OCEAN_CKPT" "$ATMOS_CKPT")
    rm -f "$WORK/gantry_args"
    if ! (cd "$REPO" && bash job_runner/coupled_train.sh exper/coupled cfg --coupled_stats 01STATS) \
        >"$WORK/out" 2>&1; then
        fail "$NAME: exit"
        cat "$WORK/out"
        return
    fi
    local MOUNTS INIT_PATHS
    MOUNTS=$(grep -A1 -x -- --dataset "$WORK/gantry_args" | grep -E '_ckpt\.tar$')
    INIT_PATHS=$(yq '.stepper_training.ocean.parameter_init.weights_path, .stepper_training.atmosphere.parameter_init.weights_path' \
        "$REPO/exper/coupled/cfg/train-config.yaml")
    if [[ "$MOUNTS" == "$EXPECTED_MOUNTS" ]]; then
        pass "$NAME: checkpoint mounts"
    else
        fail "$NAME: checkpoint mounts"
        diff <(echo "$EXPECTED_MOUNTS") <(echo "$MOUNTS")
    fi
    if [[ "$INIT_PATHS" == "$EXPECTED_INIT_PATHS" ]]; then
        pass "$NAME: parameter_init"
    else
        fail "$NAME: parameter_init"
        diff <(echo "$EXPECTED_INIT_PATHS") <(echo "$INIT_PATHS")
    fi
    if [[ "$(yq '.stepper_training.ocean.n_steps, .stepper_training.atmosphere.n_steps' \
        "$REPO/exper/coupled/cfg/train-config.yaml")" == $'4\n1' ]]; then
        pass "$NAME: other stepper_training keys kept"
    else
        fail "$NAME: other stepper_training keys kept"
    fi
}

ATMOS_MOUNT="01ATMOSDS:training_checkpoints/best_ckpt.tar:/atmos_ckpt.tar"
OCEAN_MOUNT="01OCEANDS:training_checkpoints/best_ckpt.tar:/ocean_ckpt.tar"

check_case pretrained best_ckpt best_ckpt "$ATMOS_MOUNT
$OCEAN_MOUNT" "/ocean_ckpt.tar
/atmos_ckpt.tar"
check_case both-random none none "" "null
null"
check_case ocean-random none best_ckpt "$ATMOS_MOUNT" "null
/atmos_ckpt.tar"
check_case atmos-random best_ckpt none "$OCEAN_MOUNT" "/ocean_ckpt.tar
null"

echo
if [[ $FAILURES -eq 0 ]]; then
    echo "all passed"
else
    echo "$FAILURES failed"
    exit 1
fi
