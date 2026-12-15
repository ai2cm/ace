#!/bin/bash
# Tests that evaluate.sh --dry-run picks fme.coupled.* when a path component of
# <experiment_dir>/<config_subdirectory> starts with `coupled`, whichever argument holds it.
# Runs the real script in a throwaway git repo; beaker and python are stubs, so nothing is launched.
# Usage: bash job_runner/tests/test_evaluate_coupled_config_subdir.sh
# JOB_RUNNER_SRC=<dir> tests another copy of job_runner/.

set -u

JOB_RUNNER_SRC="${JOB_RUNNER_SRC:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT

HEADER="group|tag|experiment_id|status|checkpoint|priority|min_runtime|override|results_dataset|workspace|cluster|ocean_results_dataset|atmos_results_dataset|shared_mem|n_gpus"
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
mkdir -p "$REPO/eval_configs"
echo "{}" >"$REPO/eval_configs/evaluator-config-randco2.yaml"
for DIR in exper/coupled_ft_x15 exper/atmos_from_coupled exper/uncoupled_ft exper/atmos_ft; do
    mkdir -p "$REPO/$DIR"
    echo "$HEADER
G1|rs0|01TRAINEXPER|run_randco2|best_inference_ckpt|high|||01RESULTSDS||||||1" >"$REPO/$DIR/experiments.txt"
done
git -C "$REPO" add -A
git -C "$REPO" commit -qm init

# Args: NAME EXPERIMENT_DIR CONFIG_SUBDIR VALIDATE_MODULE EVALUATOR_MODULE [FLAGS...]
check_case() {
    local NAME="$1" EXP="$2" SUBDIR="$3" VALIDATE="$4" EVALUATOR="$5"
    shift 5
    rm -f "$WORK/python.log"
    if ! (cd "$REPO" && bash job_runner/evaluate.sh "$EXP" "$SUBDIR" --config-dir eval_configs --dry-run "$@") \
        >"$WORK/out" 2>&1; then
        fail "$NAME: exit"
        cat "$WORK/out"
        return
    fi
    local OK=true
    grep -qF -- "-m $VALIDATE --config_type evaluator eval_configs/evaluator-config-randco2.yaml" \
        "$WORK/python.log" || OK=false
    [[ "$(grep -F "Job command:" "$WORK/out")" == *" $EVALUATOR eval_configs/evaluator-config-randco2.yaml"* ]] || OK=false
    if [[ "$OK" == "true" ]]; then
        pass "$NAME"
    else
        fail "$NAME"
        cat "$WORK/out" "$WORK/python.log"
    fi
}

check_case "coupled subdir: fme.coupled.*" exper coupled_ft_x15 \
    fme.coupled.validate_config fme.coupled.evaluator
check_case "coupled dir, subdir '.': fme.coupled.*" exper/coupled_ft_x15 . \
    fme.coupled.validate_config fme.coupled.evaluator
check_case "subdir containing coupled mid-name: fme.ace.*" exper atmos_from_coupled \
    fme.ace.validate_config fme.ace.evaluator
check_case "uncoupled subdir: fme.ace.*" exper uncoupled_ft \
    fme.ace.validate_config fme.ace.evaluator
check_case "atmosphere subdir: fme.ace.*" exper atmos_ft \
    fme.ace.validate_config fme.ace.evaluator
check_case "coupled subdir, lift: fme.ace.*" exper coupled_ft_x15 \
    fme.ace.validate_config fme.ace.evaluator --lift-coupled-atmosphere

echo
if [[ $FAILURES -eq 0 ]]; then
    echo "all passed"
else
    echo "$FAILURES failed"
    exit 1
fi
