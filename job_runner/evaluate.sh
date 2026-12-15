#!/bin/bash
# Wrapper script for evaluation jobs
# Usage: evaluate.sh <experiment_dir> <config_subdirectory> [--dry-run] [--config-dir <path>] [--lift-coupled-atmosphere]

set -e

# In-job coupled-to-atmosphere checkpoint lift (--lift-coupled-atmosphere)
LIFT_TOOL="job_runner/bin/extract_component_from_coupled_ckpt.py"
LIFTED_ATMOSPHERE_CKPT="/tmp/lifted_atmosphere_ckpt.tar"

# Get the directory where this script is located
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Source the shared library
source "$SCRIPT_DIR/lib.sh"

if [[ "$#" -lt 2 ]]; then
  echo "Usage: $0 <experiment_dir> <config_subdirectory> [--dry-run] [--config-dir <path>] [--lift-coupled-atmosphere]"
  echo "  - <experiment_dir>: Path to experiment directory (e.g., experiments/2025-08-08-jamesd/coupled or experiments/2025-08-08-jamesd/uncoupled)"
  echo "  - <config_subdirectory>: Subdirectory containing the evaluator config files (evaluator-config-*.yaml)"
  echo "  - --dry-run: Preview actions without launching jobs"
  echo "  - --config-dir <path>: Read the evaluator config files from this directory instead of"
  echo "      <experiment_dir>/<config_subdirectory>/. Absolute, or relative to the repo root,"
  echo "      and must resolve inside it. experiments.txt is read from <experiment_dir>/<config_subdirectory>/ either way."
  echo "  - --lift-coupled-atmosphere: Each row's checkpoint is a coupled checkpoint; the job first lifts its"
  echo "      atmosphere (and its EMA weights, if any) with $LIFT_TOOL, then runs fme.ace.evaluator on the lifted file."
  echo "      Any <experiment_dir>, coupled included. Applies to every run_<tag> row of experiments.txt,"
  echo "      so a pending coupled row whose tag is also in --config-dir launches as a lifted-atmosphere eval."
  echo "Reads <experiment_dir>/<config_subdirectory>/experiments.txt, header:"
  echo "  $(input_header EXPERIMENTS_COLUMNS)"
  exit 1
fi

# Parse positional arguments
EXPERIMENT_DIR="$1"
CONFIG_SUBDIR="$2"
shift 2

# Parse dry-run flag
parse_dry_run_flag "$@"

# Parse --config-dir flag
parse_config_dir_arg "$@"

# Parse --lift-coupled-atmosphere flag
LIFT_COUPLED_ATMOSPHERE=false
for arg in "$@"; do
    if [[ "$arg" == "--lift-coupled-atmosphere" ]]; then
        LIFT_COUPLED_ATMOSPHERE=true
    fi
done

# Initialize script environment
init_script_environment

# Determine which fme module to use: fme.ace.* when lifting, else from EXPERIMENT_DIR/CONFIG_SUBDIR
if [[ "$LIFT_COUPLED_ATMOSPHERE" != "true" ]] && is_coupled_experiment_dir "$EXPERIMENT_DIR/$CONFIG_SUBDIR"; then
    FME_MODULE_VALIDATE="fme.coupled.validate_config"
    FME_MODULE_EVALUATOR="fme.coupled.evaluator"
else
    FME_MODULE_VALIDATE="fme.ace.validate_config"
    FME_MODULE_EVALUATOR="fme.ace.evaluator"
fi

LIFT_OVERRIDE=()
if [[ "$LIFT_COUPLED_ATMOSPHERE" == "true" ]]; then
    LIFT_OVERRIDE=("checkpoint_path=$LIFTED_ATMOSPHERE_CKPT")
fi

# Construct full paths
FULL_EXPERIMENT_DIR="$REPO_ROOT/$EXPERIMENT_DIR"
INPUT_PATH="$FULL_EXPERIMENT_DIR/$CONFIG_SUBDIR/experiments.txt"

# Directory the config yaml files are read from; --config-dir redirects it.
# INPUT_PATH above is unaffected: experiments.txt always comes from the experiment directory.
CONFIG_DIR=$(resolve_config_dir "$EXPERIMENT_DIR" "$CONFIG_SUBDIR" "$CONFIG_DIR_OVERRIDE")

# Print dry-run header (no stats for evaluator)
if [[ "$DRY_RUN" == "true" ]]; then
    echo "========================================"
    echo "DRY RUN MODE - No jobs will be launched"
    echo "========================================"
    echo
    echo "Environment:"
    echo "  Repository Root: $REPO_ROOT"
    echo "  Git Branch: $GIT_BRANCH"
    echo "  Beaker Username: $BEAKER_USERNAME"
    echo "  Config Directory: $CONFIG_DIR"
    echo "  Lift Coupled Atmosphere: $LIFT_COUPLED_ATMOSPHERE"
    echo
fi

# Change to repo root so paths are valid
cd "$REPO_ROOT"

# Initialize counters for dry-run summary
TOTAL_JOBS=0
PROCESSED_JOBS=0
SKIPPED_JOBS=0
FIRST_JOB_PRINTED=false

while read TRAIN_EXPER; do
    is_job_row "$TRAIN_EXPER" || continue
    TOTAL_JOBS=$((TOTAL_JOBS + 1))
    parse_row "$TRAIN_EXPER" EXPERIMENTS_COLUMNS

    # Check if STATUS starts with "run_" (but not "run_inf_", which is for inference)
    if [[ ! "$STATUS" =~ ^run_ ]] || [[ "$STATUS" =~ ^run_inf_ ]]; then
        SKIPPED_JOBS=$((SKIPPED_JOBS + 1))
        continue
    fi

    PROCESSED_JOBS=$((PROCESSED_JOBS + 1))

    # Derive config tag and filename from STATUS
    # Example: if STATUS is "run_ICx1"
    # CURRENT_CONFIG_TAG becomes "ICx1"
    # CURRENT_CONFIG_FILENAME becomes "evaluator-config-ICx1.yaml"
    CURRENT_CONFIG_TAG=${STATUS#run_}
    CURRENT_CONFIG_FILENAME="evaluator-config-${CURRENT_CONFIG_TAG}.yaml"

    JOB_GROUP="${JOB_GROUP}-eval_${CKPT}-${CURRENT_CONFIG_TAG}"

    # Construct JOB_NAME using TAG if present
    if [[ -n "$TAG" ]]; then
        JOB_NAME="${JOB_GROUP}-${TAG}"
    else
        JOB_NAME="${JOB_GROUP}"
    fi

    # Construct relative path for gantry/python commands
    CONFIG_PATH_REL="${CONFIG_DIR}/${CURRENT_CONFIG_FILENAME}"

    # Construct absolute path for file operations
    CONFIG_PATH="${REPO_ROOT}/${CONFIG_PATH_REL}"

    if [[ ! -f "$CONFIG_PATH" ]]; then
        echo "Error: Config file not found at ${CONFIG_PATH} for JOB_NAME: ${JOB_NAME}. Skipping."
        PROCESSED_JOBS=$((PROCESSED_JOBS - 1))
        SKIPPED_JOBS=$((SKIPPED_JOBS + 1))
        continue
    fi

    require_job_name_length "$JOB_NAME"
    require_eval_n_gpus "$JOB_NAME"

    if [[ -n "$SEGMENTS" ]]; then
        echo >&2
        echo "Error: segments is '${SEGMENTS}' for JOB_NAME: ${JOB_NAME}, but ${FME_MODULE_EVALUATOR} has no" >&2
        echo "--segments flag; only inference.sh (run_inf_* rows) uses it. Leave it blank." >&2
        echo "This job and any remaining jobs in the input file were not submitted." >&2
        exit 1
    fi

    if [[ -z $PRIORITY ]]; then
        PRIORITY=normal
    fi

    if [[ -z $MIN_RUNTIME ]]; then
        MIN_RUNTIME="--min-runtime $DEFAULT_MIN_RUNTIME"
    fi

    if [[ -z $EXISTING_RESULTS_DATASET ]]; then
        EXISTING_RESULTS_DATASET=$(beaker experiment get "$EXPER_ID" --format json | jq '.[].jobs[-1].result' | grep "beaker" | cut -d'"' -f4)
    fi

    CHECKPOINT_DATASET_ARGS=(
        --dataset "$EXISTING_RESULTS_DATASET:training_checkpoints/${CKPT}.tar:/ckpt.tar"
    )

    if [[ -n $EXISTING_RESULTS_ATMOS_DATASET ]]; then
        # this is for the coupled StandaloneComponentCheckpointsConfig
        CHECKPOINT_DATASET_ARGS+=(
            --dataset "$EXISTING_RESULTS_ATMOS_DATASET:training_checkpoints/${CKPT}.tar:/atmos_ckpt.tar"
        )
    fi

    if [[ -n $EXISTING_RESULTS_OCEAN_DATASET ]]; then
        # this is for the coupled StandaloneComponentCheckpointsConfig
        CHECKPOINT_DATASET_ARGS+=(
            --dataset "$EXISTING_RESULTS_OCEAN_DATASET:training_checkpoints/${CKPT}.tar:/ocean_ckpt.tar"
        )
    fi

    # Set dummy variables for print functions
    GROUP="$JOB_GROUP"

    if [[ -z $SHARED_MEM ]]; then
        SHARED_MEM=$(default_shared_mem "$CLUSTER" "$N_GPUS")
    fi
    FME_MODULE="$FME_MODULE_EVALUATOR"

    build_cluster_args "$CLUSTER" "$WORKSPACE"
    build_fme_launch "$N_GPUS"

    # Print job info based on dry-run mode
    if [[ "$DRY_RUN" == "true" ]]; then
        if [[ "$FIRST_JOB_PRINTED" == "false" ]]; then
            print_detailed_job_info
            FIRST_JOB_PRINTED=true
        else
            print_condensed_job_info "$JOB_NAME" "$CONFIG_PATH_REL" "$CLUSTER" "$N_GPUS" "$SHARED_MEM" "$PRIORITY"
        fi
    else
        echo
        echo "Launching ${EXPERIMENT_DIR} evaluator job:"
        echo " - Config path: ${CONFIG_PATH_REL}"
        echo " - Group: ${JOB_GROUP}"
        echo " - Checkpoint: ${CKPT}"
        echo " - Training results dataset ID: ${EXISTING_RESULTS_DATASET}"
        echo " - Cluster: ${CLUSTER}"
        echo " - GPUs: ${N_GPUS}"
        echo " - Shared memory: ${SHARED_MEM}"
        echo " - Priority: ${PRIORITY}"
        echo " - ${MIN_RUNTIME}"
        echo " - --override args: ${OVERRIDE_ARGS} ${LIFT_OVERRIDE[*]}"
        echo " - Lift coupled atmosphere: ${LIFT_COUPLED_ATMOSPHERE}"

        echo
    fi

    # Validate config (use relative path)
    # Re-tokenize OVERRIDE_ARGS via eval so single quotes in the input file group
    # list/dict values with spaces into single argv elements (literal quotes read
    # from the file are otherwise ignored by word-splitting).
    eval "OVERRIDE_ARGV=($OVERRIDE_ARGS)"
    validate_config_once "$FME_MODULE_VALIDATE" evaluator "$CONFIG_PATH_REL" "${OVERRIDE_ARGV[@]}" "${LIFT_OVERRIDE[@]}"

    JOB_COMMAND=("${FME_LAUNCH[@]}" "$FME_MODULE_EVALUATOR" "$CONFIG_PATH_REL" --override "${OVERRIDE_ARGV[@]}" "${LIFT_OVERRIDE[@]}")
    if [[ "$LIFT_COUPLED_ATMOSPHERE" == "true" ]]; then
        JOB_COMMAND=(bash -c "python -I $LIFT_TOOL /ckpt.tar $LIFTED_ATMOSPHERE_CKPT --component atmosphere && exec \"\$@\"" lift-coupled-atmosphere "${JOB_COMMAND[@]}")
    fi
    if [[ "$DRY_RUN" == "true" ]]; then
        printf '    Job command:'
        printf ' %q' "${JOB_COMMAND[@]}"
        echo
    fi

    # Run gantry command unless in dry-run mode
    if [[ "$DRY_RUN" != "true" ]]; then
        echo "$JOB_NAME"
        gantry run \
            --name "$JOB_NAME" \
            --description "Run ${EXPERIMENT_DIR} evaluator" \
            --beaker-image "$(cat "$REPO_ROOT/latest_deps_only_image.txt")" \
            --priority "$PRIORITY" \
            $MIN_RUNTIME \
            --no-auto-resume \
            "${CLUSTER_ARGS[@]}" \
            --weka climate-default:/climate-default \
            --env WANDB_USERNAME="$WANDB_USERNAME" \
            --env WANDB_NAME="$JOB_NAME" \
            --env WANDB_JOB_TYPE=inference \
            --env WANDB_RUN_GROUP="$JOB_GROUP" \
            --env GOOGLE_APPLICATION_CREDENTIALS=/tmp/google_application_credentials.json \
            --env-secret WANDB_API_KEY=wandb-api-key-ai2cm-sa \
            --dataset-secret google-credentials:/tmp/google_application_credentials.json \
            "${CHECKPOINT_DATASET_ARGS[@]}" \
            --gpus "$N_GPUS" \
            --shared-memory $SHARED_MEM \
            --budget ai2/atec-climate \
            --system-python \
            --install "pip install --no-deps ." \
            -- "${JOB_COMMAND[@]}"
        echo
    fi
done <"$INPUT_PATH"

# Print dry-run summary
if [[ "$DRY_RUN" == "true" ]]; then
    echo
    echo "----------------------------------------"
    echo "SUMMARY"
    echo "----------------------------------------"
    echo "Total Jobs in File: $TOTAL_JOBS"
    echo "  - Will Process: $PROCESSED_JOBS (STATUS=run_*, excluding run_inf_*)"
    echo "  - Will Skip: $SKIPPED_JOBS (STATUS!=run_* or STATUS=run_inf_*)"
    echo
    echo "Actions that WOULD be taken:"
    echo "  - Launch $PROCESSED_JOBS evaluation jobs"
    echo
    echo "========================================"
    echo "DRY RUN COMPLETE - No changes were made"
    echo "========================================"
fi
