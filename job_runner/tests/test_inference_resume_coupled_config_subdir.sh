#!/bin/bash
# Tests that inference.sh and resume.sh --dry-run pick fme.coupled.* when a path component of
# <experiment_dir>/<config_subdirectory> starts with `coupled`, whichever argument holds it.
# Runs the real scripts in a throwaway git repo; beaker and python are stubs, so nothing is launched.
# Usage: bash job_runner/tests/test_inference_resume_coupled_config_subdir.sh
# JOB_RUNNER_SRC=<dir> tests another copy of job_runner/.

set -u

JOB_RUNNER_SRC="${JOB_RUNNER_SRC:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT

EXPERIMENTS_HEADER="group|tag|experiment_id|status|checkpoint|priority|min_runtime|override|results_dataset|workspace|cluster|ocean_results_dataset|atmos_results_dataset|shared_mem|n_gpus"
RESUMING_HEADER="group|tag|wandb_project|wandb_id|skip_or_train|priority|cluster|n_gpus|shared_mem|retries|workspace|override|results_dataset|results_dataset_ocean|results_dataset_atmos|min_runtime|config"
FAILURES=0

fail() {
    echo "FAIL: $*"
    FAILURES=$((FAILURES + 1))
}

pass() {
    echo "ok: $*"
}

mkdir -p "$WORK/bin"
cat >"$WORK/bin/beaker" <<'STUB'
#!/bin/bash
if [[ "$1 $2" == "account whoami" ]]; then
    echo '[{"name": "tester"}]'
fi
STUB
cat >"$WORK/bin/python" <<STUB
#!/bin/bash
echo "\$*" >>"$WORK/python.log"
STUB
chmod +x "$WORK/bin/"*
export PATH="$WORK/bin:$PATH"

REPO="$WORK/repo"
git init -q -b main "$REPO"
git -C "$REPO" config user.email test@example.com
git -C "$REPO" config user.name test
cp -r "$JOB_RUNNER_SRC" "$REPO/job_runner"
echo image >"$REPO/latest_deps_only_image.txt"
mkdir -p "$REPO/inf_configs"
echo "{}" >"$REPO/inf_configs/inference-config-ic1.yaml"
for DIR in exper/coupled_ft_x15 exper/atmos_from_coupled exper/uncoupled_ft exper/atmos_ft; do
    mkdir -p "$REPO/$DIR"
    echo "$EXPERIMENTS_HEADER
G1|rs0|01TRAINEXPER|run_inf_ic1|best_inference_ckpt|high|||01RESULTSDS||||||1" >"$REPO/$DIR/experiments.txt"
    echo "$RESUMING_HEADER
G1|rs0|proj|wandbid|train|high||1|||||01RESULTSDS|||8h|" >"$REPO/$DIR/resuming.txt"
done
git -C "$REPO" add -A
git -C "$REPO" commit -qm init

# Args: NAME EXPERIMENT_DIR CONFIG_SUBDIR COUPLED(true|false)
check_inference() {
    local NAME="inference.sh $1" EXP="$2" SUBDIR="$3" MOD=fme.ace
    [[ "$4" == "true" ]] && MOD=fme.coupled
    rm -f "$WORK/python.log"
    if ! (cd "$REPO" && bash job_runner/inference.sh "$EXP" "$SUBDIR" --config-dir inf_configs --dry-run) \
        >"$WORK/out" 2>&1; then
        fail "$NAME: exit"
        cat "$WORK/out"
        return
    fi
    local OK=true
    grep -qF -- "-m $MOD.validate_config --config_type inference inf_configs/inference-config-ic1.yaml" \
        "$WORK/python.log" || OK=false
    [[ "$(grep -F "Job command:" "$WORK/out")" == *" $MOD.inference inf_configs/inference-config-ic1.yaml"* ]] || OK=false
    if [[ "$OK" == "true" ]]; then
        pass "$NAME: $MOD.*"
    else
        fail "$NAME: want $MOD.*"
        cat "$WORK/out" "$WORK/python.log"
    fi
}

# Args: NAME EXPERIMENT_DIR CONFIG_SUBDIR COUPLED(true|false)
check_resume() {
    local NAME="resume.sh $1" EXP="$2" SUBDIR="$3" MOD=fme.ace.train
    [[ "$4" == "true" ]] && MOD=fme.coupled.train
    if ! (cd "$REPO" && bash job_runner/resume.sh "$EXP" "$SUBDIR" --atmos_stats stats --dry-run) \
        >"$WORK/out" 2>&1; then
        fail "$NAME: exit"
        cat "$WORK/out"
        return
    fi
    if grep -qx "  FME Module: $MOD" "$WORK/out"; then
        pass "$NAME: $MOD"
    else
        fail "$NAME: want $MOD"
        cat "$WORK/out"
    fi
}

for CHECK in check_inference check_resume; do
    $CHECK "coupled subdir" exper coupled_ft_x15 true
    $CHECK "coupled dir, subdir '.'" exper/coupled_ft_x15 . true
    $CHECK "subdir containing coupled mid-name" exper atmos_from_coupled false
    $CHECK "uncoupled subdir" exper uncoupled_ft false
    $CHECK "atmosphere subdir" exper atmos_ft false
done

echo
if [[ $FAILURES -eq 0 ]]; then
    echo "all passed"
else
    echo "$FAILURES failed"
    exit 1
fi
