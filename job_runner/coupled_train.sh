#!/bin/bash
# Wrapper script for coupled training jobs
# Usage: coupled_train.sh <experiment_dir> <config_subdirectory> [--atmos_stats <path>] [--ocean_stats <path>] [--coupled_stats <path>] [--dry-run] [--eval-config-dir <path> [--eval-checkpoints <ckpt>[,<ckpt>...]] [--eval-priority <priority>] [--eval-cluster <cluster>]]

set -e

# Get the directory where this script is located
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Source the shared library
source "$SCRIPT_DIR/lib.sh"

if [[ "$#" -lt 2 ]]; then
  echo "Usage: $0 <experiment_dir> <config_subdirectory> [--atmos_stats <path>] [--ocean_stats <path>] [--coupled_stats <path>] [--dry-run] [--eval-config-dir <path> [--eval-checkpoints <ckpt>[,<ckpt>...]] [--eval-priority <priority>] [--eval-cluster <cluster>]]"
  echo "  - <experiment_dir>: Path to experiment directory (e.g., experiments/2025-08-08-jamesd/coupled)"
  echo "  - <config_subdirectory>: Subdirectory containing the 'train-config.yaml' to use."
  echo "  - --atmos_stats: Override atmosphere stats data path (optional)"
  echo "  - --ocean_stats: Override ocean stats data path (optional)"
  echo "  - --coupled_stats: Override with coupled stats dataset containing coupled_atmosphere and uncoupled_ocean subdirs (optional, mutually exclusive with --atmos_stats/--ocean_stats)"
  echo "  - --dry-run: Preview actions without launching jobs or committing changes"
  echo "  - --eval-config-dir <path>: Directory of evaluator-config-<tag>.yaml files (optional). Absolute, or"
  echo "      relative to the repo root, and must resolve inside it. Each submitted run gets one wait_<tag>"
  echo "      row per file in experiments.txt, carrying the training's experiment ID, and no training row."
  echo "  - --eval-checkpoints <ckpt>[,<ckpt>...]: With --eval-config-dir, one wait_<tag> row per file and"
  echo "      checkpoint (e.g. ema_ckpt_0001,ema_ckpt_0002) instead of one best_inference_ckpt row per file."
  echo "      Checkpoint names are [A-Za-z0-9_.] (no -)."
  echo "  - --eval-priority <priority>: With --eval-config-dir, the wait_<tag> rows' priority, one of"
  echo "      ${EVAL_PRIORITIES[*]} (default $EVAL_WAIT_PRIORITY)."
  echo "  - --eval-cluster <cluster>: With --eval-config-dir, the wait_<tag> rows' cluster: one of"
  echo "      ${EVAL_CLUSTER_ALIASES[*]}, or a node_caps.txt cluster as <name> or ai2/<name>"
  echo "      ($(node_caps_clusters | paste -sd' ')). Default blank (h100)."
  echo "Reads <experiment_dir>/<config_subdirectory>/pretraining.txt, header:"
  echo "  $(input_header PRETRAINING_COLUMNS)"
  echo "  {ocean,atmos}_ckpt_type '$RANDOM_INIT_CKPT_TYPE': that component starts from random weights. Its pretraining"
  echo "  run still supplies the stepper config; no checkpoint is mounted and"
  echo "  stepper_training.<component>.parameter_init is removed from the generated config."
  exit 1
fi

# Parse positional arguments
EXPERIMENT_DIR="$1"
CONFIG_SUBDIR="$2"
shift 2

# Parse dry-run flag first
parse_dry_run_flag "$@"

# Parse optional stats arguments
parse_stats_args "$@"
validate_stats_args

# Parse --eval-config-dir flag
parse_eval_config_dir_arg "$@"

# Initialize script environment
init_script_environment

# Evaluator config tags for the wait_<tag> rows (none without --eval-config-dir)
resolve_eval_config_dir "$EXPERIMENT_DIR" "$CONFIG_SUBDIR"

# Mode-specific configuration
FME_MODULE="fme.coupled.train"
INPUT_FILE="pretraining.txt"
CONFIG_FILENAME="train-config.yaml"
TEMPLATE_CONFIG_FILENAME="train-config-template.yaml"

# Construct absolute paths for file operations
FULL_EXPERIMENT_DIR="$REPO_ROOT/$EXPERIMENT_DIR"
CONFIG_PATH="$FULL_EXPERIMENT_DIR/$CONFIG_SUBDIR/$CONFIG_FILENAME"
TEMPLATE_CONFIG_PATH="$FULL_EXPERIMENT_DIR/$CONFIG_SUBDIR/$TEMPLATE_CONFIG_FILENAME"
INPUT_PATH="$FULL_EXPERIMENT_DIR/$CONFIG_SUBDIR/$INPUT_FILE"

# Construct relative paths for gantry/python commands
CONFIG_PATH_REL="$EXPERIMENT_DIR/$CONFIG_SUBDIR/$CONFIG_FILENAME"

# Print dry-run header (includes stats config)
print_dry_run_header

# Print stats config if not in dry-run mode
if [[ "$DRY_RUN" != "true" ]]; then
    print_stats_config
fi

# Change to repo root so paths are valid
cd "$REPO_ROOT"

# Initialize counters for dry-run summary
TOTAL_JOBS=0
PROCESSED_JOBS=0
SKIPPED_JOBS=0
FIRST_JOB_PRINTED=false

while read PRETRAINING; do
    is_job_row "$PRETRAINING" || continue
    TOTAL_JOBS=$((TOTAL_JOBS + 1))
    parse_row "$PRETRAINING" PRETRAINING_COLUMNS
    if [[ -z $SHARED_MEM ]]; then
        SHARED_MEM=$(default_shared_mem "$CLUSTER" "$N_GPUS")
    fi

    if [[ "$STATUS" != "train" ]]; then
        SKIPPED_JOBS=$((SKIPPED_JOBS + 1))
        continue
    fi

    PROCESSED_JOBS=$((PROCESSED_JOBS + 1))

    if [[ -z $RETRIES ]]; then
        RETRIES=0
    fi

    if [[ -z $MIN_RUNTIME ]]; then
        MIN_RUNTIME=$DEFAULT_MIN_RUNTIME
    fi

    JOB_GROUP="${GROUP}"
    JOB_NAME=$(build_job_name "$JOB_GROUP" "$TAG" "train")
    require_job_name_length "$JOB_NAME"

    # Get experiment IDs and datasets
    ATMOS_EXPER_ID=""
    OCEAN_EXPER_ID=""
    if [[ -z $EXISTING_RESULTS_ATMOS_DATASET ]]; then
        ATMOS_EXPER_ID=$(get_experiment_from_wandb "$ATMOS_PROJECT" "$ATMOS_WANDB_ID")
        EXISTING_RESULTS_ATMOS_DATASET=$(get_beaker_dataset_from_experiment "$ATMOS_EXPER_ID")
    fi
    if [[ -z $EXISTING_RESULTS_OCEAN_DATASET ]]; then
        OCEAN_EXPER_ID=$(get_experiment_from_wandb "$OCEAN_PROJECT" "$OCEAN_WANDB_ID")
        EXISTING_RESULTS_OCEAN_DATASET=$(get_beaker_dataset_from_experiment "$OCEAN_EXPER_ID")
    fi

    # Build cluster and stats args
    build_cluster_args "$CLUSTER" "$WORKSPACE"
    build_stats_dataset_args

    # Create config from template
    bash "$SCRIPT_DIR/create_coupled_train_config.sh" \
        "$EXISTING_RESULTS_ATMOS_DATASET" \
        "$EXISTING_RESULTS_OCEAN_DATASET" \
        "$TEMPLATE_CONFIG_PATH" \
        "$CONFIG_PATH"

    # Checkpoint mounts; a random-init component gets none and no parameter_init
    CHECKPOINT_DATASET_ARGS=()
    if [[ "$ATMOS_CKPT" == "$RANDOM_INIT_CKPT_TYPE" ]]; then
        remove_component_parameter_init "$CONFIG_PATH" atmosphere
    else
        CHECKPOINT_DATASET_ARGS+=(--dataset "$EXISTING_RESULTS_ATMOS_DATASET:training_checkpoints/$ATMOS_CKPT.tar:/atmos_ckpt.tar")
    fi
    if [[ "$OCEAN_CKPT" == "$RANDOM_INIT_CKPT_TYPE" ]]; then
        remove_component_parameter_init "$CONFIG_PATH" ocean
    else
        CHECKPOINT_DATASET_ARGS+=(--dataset "$EXISTING_RESULTS_OCEAN_DATASET:training_checkpoints/$OCEAN_CKPT.tar:/ocean_ckpt.tar")
    fi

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
        echo "Launching coupled training job:"
        echo " - Job name: ${JOB_NAME}"
        echo " - Config: ${CONFIG_PATH_REL}"
        echo " - Atmosphere training experiment ID: ${ATMOS_EXPER_ID}"
        echo " - Atmosphere results dataset ID: ${EXISTING_RESULTS_ATMOS_DATASET}"
        echo " - Atmosphere checkpoint type: ${ATMOS_CKPT}"
        echo " - Ocean training experiment ID: ${OCEAN_EXPER_ID}"
        echo " - Ocean results dataset ID: ${EXISTING_RESULTS_OCEAN_DATASET}"
        echo " - Ocean checkpoint type: ${OCEAN_CKPT}"
        echo " - Priority: ${PRIORITY}"
        echo " - Cluster: ${CLUSTER} (${RETRIES} retries)"
        echo " - Workspace: ${WORKSPACE}"
        echo " - GPUs: ${N_GPUS}"
        echo " - Shared memory: ${SHARED_MEM}"
        echo " - Override: ${OVERRIDE_ARGS}"
    fi

    # Validate config (use relative path)
    # Re-tokenize OVERRIDE_ARGS via eval so single quotes in the input file group
    # list/dict values with spaces into single argv elements (literal quotes read
    # from the file are otherwise ignored by word-splitting).
    eval "OVERRIDE_ARGV=($OVERRIDE_ARGS)"
    python -m fme.coupled.validate_config "$CONFIG_PATH_REL" --config_type train --override "${OVERRIDE_ARGV[@]}"

    # Commit config if changed (use absolute path)
    git_commit_and_push_with_dry_run "$CONFIG_PATH" "${JOB_NAME}" "$GIT_BRANCH"

    if [[ "$DRY_RUN" != "true" ]]; then
        echo
    fi

    # Run the job (use relative path for CONFIG_PATH)
    CONFIG_PATH="$CONFIG_PATH_REL" MIN_RUNTIME="$MIN_RUNTIME" EXPERIMENT_ID=$(run_gantry_training_job_with_dry_run "Run coupled training from uncoupled pretraining: ${JOB_GROUP}")

    # Stop the loop if beaker did not return an experiment ID
    require_experiment_id "$EXPERIMENT_ID" "$JOB_NAME"

    # Append the training row, or its wait_<tag> rows, to experiments.txt
    record_training_with_dry_run "$EXPERIMENT_DIR" "$CONFIG_SUBDIR" "$JOB_GROUP" "$TAG" \
        "$EXPERIMENT_ID" "$GIT_BRANCH"

done <"$INPUT_PATH"

# Print submission and dry-run summaries
print_submission_summary
print_dry_run_summary "$TOTAL_JOBS" "$PROCESSED_JOBS" "$SKIPPED_JOBS"
