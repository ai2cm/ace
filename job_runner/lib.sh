#!/bin/bash
# Shared library for coupled/uncoupled training job scripts
# Provides common functions for argument parsing, dataset mounting, and gantry job submission

set -e

# Parse stats-related command line arguments
# Sets ATMOS_STATS_DATA, OCEAN_STATS_DATA, and COUPLED_STATS_DATA variables
# Usage: parse_stats_args "$@"
parse_stats_args() {
    while [[ $# -gt 0 ]]; do
        case $1 in
            --atmos_stats)
                ATMOS_STATS_DATA="$2"
                shift 2
                ;;
            --ocean_stats)
                OCEAN_STATS_DATA="$2"
                shift 2
                ;;
            --coupled_stats)
                COUPLED_STATS_DATA="$2"
                shift 2
                ;;
            *)
                # Unknown option - let the caller handle it
                shift
                ;;
        esac
    done
}

# Validate that --coupled_stats is not used with --atmos_stats or --ocean_stats
# Exits with error if validation fails
validate_stats_args() {
    if [[ -n "$COUPLED_STATS_DATA" ]] && [[ -n "$ATMOS_STATS_DATA" || -n "$OCEAN_STATS_DATA" ]]; then
        echo "Error: --coupled_stats cannot be used together with --atmos_stats or --ocean_stats"
        exit 1
    fi
    if [[ -z "$COUPLED_STATS_DATA" ]] && [[ -z "$ATMOS_STATS_DATA" ]] && [[ -z "$OCEAN_STATS_DATA" ]]; then
        echo "Error: stats must be provided"
        exit 1
    fi
}

# Build CLUSTER_ARGS array based on cluster and workspace parameters
# Args: $1 = CLUSTER, $2 = WORKSPACE (optional)
# Sets global CLUSTER_ARGS array and WORKSPACE variable
build_cluster_args() {
    local CLUSTER="$1"
    local WORKSPACE="${2:-}"

    if [[ "$CLUSTER" == "a100+h100" ]]; then
        if [[ -z "$WORKSPACE" ]]; then
            WORKSPACE=ai2/ace
        fi
        CLUSTER_ARGS=(
            --workspace "$WORKSPACE"
            --cluster ceres
            --cluster jupiter
            --cluster saturn
        )
    elif [[ "$CLUSTER" == "jupiter+titan" ]]; then
        if [[ -z "$WORKSPACE" ]]; then
            WORKSPACE=ai2/ace
        fi
        CLUSTER_ARGS=(
            --workspace "$WORKSPACE"
            --cluster jupiter
            --cluster titan
        )
    elif [[ "$CLUSTER" == "a100" ]]; then
        if [[ -z "$WORKSPACE" ]]; then
            WORKSPACE=ai2/ace
        fi
        CLUSTER_ARGS=(
            --workspace "$WORKSPACE"
            --cluster saturn
        )
    elif [[ "$CLUSTER" == "b200" ]]; then
        if [[ -z "$WORKSPACE" ]]; then
            WORKSPACE=ai2/climate-titan
        fi
        CLUSTER_ARGS=(
            --workspace "$WORKSPACE"
            --cluster titan
        )
    elif [[ -z "$CLUSTER" || "$CLUSTER" == "h100" ]]; then
        if [[ -z "$WORKSPACE" ]]; then
            WORKSPACE=ai2/ace
        fi
        # Default: h100
        CLUSTER_ARGS=(
            --workspace "$WORKSPACE"
            --cluster ceres
            --cluster jupiter
        )
    else
        if [[ -z "$WORKSPACE" ]]; then
            WORKSPACE=ai2/ace
        fi
        # Specific cluster provided
        CLUSTER_ARGS=(
            --workspace "$WORKSPACE"
            --cluster "$CLUSTER"
        )
    fi

    # Export WORKSPACE so it's available to caller
    export WORKSPACE
}

# Default --shared-memory from the node caps table when the job row leaves it blank.
# Args: $1 = CLUSTER alias or beaker cluster name, $2 = N_GPUS
# Env:  SHARED_MEM_FRACTION (default 0.8) of the job's N_GPUS/gpus_per_node slice of node RAM
# Prints e.g. "1494GiB". Aliases spanning several clusters take the smallest node.
# Unrecognized clusters fall back to N_GPUS x 64GiB.
default_shared_mem() {
    local CLUSTER="$1"
    local N_GPUS="$2"
    local FALLBACK="64GiB"
    if [[ "$N_GPUS" =~ ^[1-9][0-9]*$ ]]; then
        FALLBACK="$((N_GPUS * 64))GiB"
    fi
    local FRACTION="${SHARED_MEM_FRACTION:-0.8}"
    local CAPS_FILE
    CAPS_FILE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/node_caps.txt"

    local MEMBERS
    case "$CLUSTER" in
        ""|h100)   MEMBERS="ceres jupiter" ;;
        a100)      MEMBERS="saturn" ;;
        b200)      MEMBERS="titan" ;;
        a100+h100) MEMBERS="saturn ceres jupiter" ;;
        jupiter+titan) MEMBERS="jupiter titan" ;;
        *)         MEMBERS="${CLUSTER#ai2/}" ;;
    esac

    if [[ ! -f "$CAPS_FILE" || ! "$N_GPUS" =~ ^[0-9]+$ || "$N_GPUS" -eq 0 ]]; then
        echo "$FALLBACK"
        return
    fi

    # min over members of fraction * n_gpus/gpus_per_node * node_mem_limit_gib, floored
    local RESULT
    RESULT=$(awk -F'|' -v members="$MEMBERS" -v n="$N_GPUS" -v f="$FRACTION" '
        BEGIN { split(members, m, " "); for (i in m) want[m[i]] = 1; best = -1 }
        /^#/ || $1 == "cluster" { next }
        ($1 in want) {
            v = int(f * n / $3 * $4); found[$1] = 1
            if (best < 0 || v < best) best = v
        }
        END {
            for (c in want) if (!(c in found)) { best = -1; break }
            if (best > 0) printf "%dGiB\n", best
        }' "$CAPS_FILE")

    if [[ -n "$RESULT" ]]; then
        echo "$RESULT"
    else
        echo "$FALLBACK"
    fi
}

# Build STATS_DATASET_ARGS array based on stats configuration
# Handles both coupled and separate stats datasets
# Sets global STATS_DATASET_ARGS array
build_stats_dataset_args() {
    if [[ -n "$COUPLED_STATS_DATA" ]]; then
        STATS_DATASET_ARGS=(
            --dataset "$COUPLED_STATS_DATA:coupled_atmosphere:/atmos_stats"
            --dataset "$COUPLED_STATS_DATA:ocean:/ocean_stats"
        )
    else
        STATS_DATASET_ARGS=()
        if [[ -n $ATMOS_STATS_DATA ]]; then
            STATS_DATASET_ARGS+=(--dataset "$ATMOS_STATS_DATA:/atmos_stats")
        fi
        if [[ -n $OCEAN_STATS_DATA ]]; then
            STATS_DATASET_ARGS+=(--dataset "$OCEAN_STATS_DATA:/ocean_stats")
        fi
    fi
}

# Get beaker dataset ID from experiment ID
# Args: $1 = EXPERIMENT_ID
# Outputs: dataset ID to stdout
get_beaker_dataset_from_experiment() {
    local EXPER_ID="$1"
    beaker experiment get "$EXPER_ID" --format json |
        jq '.[].jobs[-1].result' | grep "beaker" | cut -d'"' -f4
}

# Convert wandb project and run ID to beaker experiment ID
# Args: $1 = PROJECT, $2 = WANDB_ID
# Outputs: experiment ID to stdout
get_experiment_from_wandb() {
    local PROJECT="$1"
    local WANDB_ID="$2"
    local REPO_ROOT=$(git rev-parse --show-toplevel)

    python "$REPO_ROOT/scripts/wandb/wandb_to_beaker_experiment.py" \
        --project "$PROJECT" --wandb_id "$WANDB_ID"
}

# Commit and push a file to git
# Args: $1 = FILE_PATH, $2 = COMMIT_MESSAGE, $3 = GIT_BRANCH
git_commit_and_push() {
    local FILE_PATH="$1"
    local COMMIT_MESSAGE="$2"
    local GIT_BRANCH="$3"

    if git status --porcelain "$FILE_PATH" | grep -q .; then
        git add "$FILE_PATH"
        git commit -m"$COMMIT_MESSAGE"
        git push origin "$GIT_BRANCH"
    fi
}

# Run a gantry training job with common parameters
# This function expects several variables to be set by the caller:
#   Required:
#     JOB_NAME, JOB_GROUP, PRIORITY, RETRIES, N_GPUS, SHARED_MEM
#     FME_MODULE, CONFIG_PATH (relative to repo root), BEAKER_USERNAME
#     CLUSTER_ARGS (array), STATS_DATASET_ARGS (array)
#   Optional:
#     CHECKPOINT_DATASET_ARGS (array) - additional dataset mounts
#     OVERRIDE_ARGS - config override arguments
#     MIN_RUNTIME (default: $DEFAULT_MIN_RUNTIME) - gantry --min-runtime value, e.g. "0", "30m", "1h", "8h"
#   Note: CONFIG_PATH must be relative to repo root for gantry run
#   Note: training jobs always keep auto-resume enabled (server default);
#         we never emit --no-auto-resume on the training path.
# Returns: Experiment ID
run_gantry_training_job() {
    local REPO_ROOT=$(git rev-parse --show-toplevel)
    local DESCRIPTION="${1:-Training job}"
    local MIN_RUNTIME="${MIN_RUNTIME:-$DEFAULT_MIN_RUNTIME}"

    # Build override argv. Re-tokenize via eval so single quotes in finetuning.txt
    # group list/dict values with spaces into single argv elements (literal quotes
    # read from the file are otherwise ignored by word-splitting).
    local OVERRIDE=()
    if [[ -n "${OVERRIDE_ARGS:-}" ]]; then
        local OVERRIDE_ARGV
        eval "OVERRIDE_ARGV=($OVERRIDE_ARGS)"
        OVERRIDE=(--override "${OVERRIDE_ARGV[@]}")
    fi

    # Initialize checkpoint args if not set
    if [[ -z "${CHECKPOINT_DATASET_ARGS+x}" ]]; then
        CHECKPOINT_DATASET_ARGS=()
    fi

    local EXPERIMENT_ID=$(
        gantry run \
            --name "$JOB_NAME" \
            --description "$DESCRIPTION" \
            --beaker-image "$(cat "$REPO_ROOT/latest_deps_only_image.txt")" \
            --priority "$PRIORITY" \
            --min-runtime "$MIN_RUNTIME" \
            --retries "$RETRIES" \
            "${CLUSTER_ARGS[@]}" \
            --weka climate-default:/climate-default \
            --env WANDB_USERNAME="$WANDB_USERNAME" \
            --env WANDB_NAME="$JOB_NAME" \
            --env WANDB_JOB_TYPE=training \
            --env WANDB_RUN_GROUP="$JOB_GROUP" \
            --env GOOGLE_APPLICATION_CREDENTIALS=/tmp/google_application_credentials.json \
            --env NCCL_DEBUG="${NCCL_DEBUG:-WARN}" \
            --env NCCL_DEBUG_FILE="${NCCL_DEBUG_FILE:-/results/nccl_debug.%h.%p.log}" \
            --env-secret WANDB_API_KEY=wandb-api-key-ai2cm-sa \
            --dataset-secret google-credentials:/tmp/google_application_credentials.json \
            "${STATS_DATASET_ARGS[@]}" \
            "${CHECKPOINT_DATASET_ARGS[@]}" \
            --gpus "$N_GPUS" \
            --shared-memory "$SHARED_MEM" \
            --budget ai2/atec-climate \
            --system-python \
            --install "pip install --no-deps ." \
            -- torchrun --nproc_per_node "$N_GPUS" -m $FME_MODULE "$CONFIG_PATH" "${OVERRIDE[@]}" |
            tee /dev/tty |
            sed -n 's|.*https://beaker\.org/ex/\([A-Z0-9]*\).*|\1|p'
    )

    echo "$EXPERIMENT_ID"
}

# Print stats configuration for debugging
print_stats_config() {
    echo
    if [[ -n "${COUPLED_STATS_DATA:-}" ]]; then
        echo "Using coupled stats dataset: ${COUPLED_STATS_DATA}"
    else
        echo "Using the following stats:"
        echo " - Atmosphere: ${ATMOS_STATS_DATA}"
        echo " - Ocean: ${OCEAN_STATS_DATA}"
    fi
}

# Get Beaker username from account info
# Outputs: Beaker username to stdout
# Example: BEAKER_USERNAME=$(get_beaker_username)
get_beaker_username() {
    beaker account whoami --format=json | jq -r '.[0].name'
}

# Build job name from group and optional tag
# Args:
#   $1 - JOB_GROUP (required)
#   $2 - TAG (optional)
#   $3 - SUFFIX (optional, defaults to "train")
# Outputs: Job name to stdout
# Example: JOB_NAME=$(build_job_name "$GROUP" "$TAG" "train")
build_job_name() {
    local GROUP="$1"
    local TAG="${2:-}"
    local SUFFIX="${3:-train}"

    if [[ -n "$TAG" ]]; then
        echo "${GROUP}-${TAG}-${SUFFIX}"
    else
        echo "${GROUP}-${SUFFIX}"
    fi
}

# Longest experiment name the beaker server accepts. gantry passes --name
# through unchecked, so an over-long name only fails at submission.
MAX_JOB_NAME_LENGTH=128

# Stop the submission loop if JOB_NAME is longer than MAX_JOB_NAME_LENGTH.
# Runs in dry-run mode too, so an over-long name is caught before launch.
# Args: JOB_NAME
require_job_name_length() {
    local JOB_NAME="$1"
    local LENGTH=${#JOB_NAME}

    if (( LENGTH > MAX_JOB_NAME_LENGTH )); then
        echo >&2
        echo "Error: job name is ${LENGTH} characters, $((LENGTH - MAX_JOB_NAME_LENGTH)) over the ${MAX_JOB_NAME_LENGTH}-character beaker limit:" >&2
        echo "  ${JOB_NAME}" >&2
        echo "This job and any remaining jobs in the input file were not submitted." >&2
        exit 1
    fi
}

# Default a blank N_GPUS to 1 (experiments.txt rows without the n_gpus column);
# stop the submission loop unless it is then a positive integer.
# Args: JOB_NAME
require_eval_n_gpus() {
    N_GPUS="${N_GPUS:-1}"
    if [[ ! "$N_GPUS" =~ ^[1-9][0-9]*$ ]]; then
        echo >&2
        echo "Error: n_gpus must be a positive integer, got '${N_GPUS}' for JOB_NAME: $1" >&2
        echo "This job and any remaining jobs in the input file were not submitted." >&2
        exit 1
    fi
}

# Set SEGMENTS_ARGS to `--segments N` for an experiments.txt row whose
# segments column is N, or to nothing when it is blank (or the column is
# absent); stop the submission loop unless N is a positive integer.
# Args: JOB_NAME
build_inference_segments_args() {
    SEGMENTS_ARGS=()
    [[ -n "${SEGMENTS:-}" ]] || return 0
    if [[ ! "$SEGMENTS" =~ ^[1-9][0-9]*$ ]]; then
        echo >&2
        echo "Error: segments must be a positive integer or blank, got '${SEGMENTS}' for JOB_NAME: $1" >&2
        echo "This job and any remaining jobs in the input file were not submitted." >&2
        exit 1
    fi
    SEGMENTS_ARGS=(--segments "$SEGMENTS")
}

# Set FME_LAUNCH to the command prefix that runs an fme module on N_GPUS
# processes: `python -I -m` for one, single-node torchrun for more.
# Args: N_GPUS
build_fme_launch() {
    if (( $1 > 1 )); then
        FME_LAUNCH=(torchrun --nproc_per_node "$1" -m)
    else
        FME_LAUNCH=(python -I -m)
    fi
}

# True when a path component of PATH starts with `coupled`
# (`.../coupled`, `.../coupled_ft/...`), not `.../uncoupled` or `.../atmos_from_coupled`.
# Args: PATH (EXPERIMENT_DIR/CONFIG_SUBDIR in {evaluate,inference,resume}.sh)
is_coupled_experiment_dir() {
    local COUPLED_COMPONENT='(^|/)coupled'
    [[ "$1" =~ $COUPLED_COMPONENT ]]
}

# Delete stepper_training.<COMPONENT>.parameter_init from a coupled train
# config, so that component starts from random weights.
# Args: CONFIG_PATH, COMPONENT (ocean | atmosphere)
remove_component_parameter_init() {
    COMPONENT="$2" yq -i 'del(.stepper_training[env(COMPONENT)].parameter_init)' "$1"
}

# Append experiment result to experiments.txt and commit
# Args:
#   $1 - EXPERIMENT_DIR (e.g., "experiments/2025-08-08-jamesd/coupled")
#   $2 - CONFIG_SUBDIR (e.g., "v2025-06-03-fto")
#   $3 - JOB_GROUP
#   $4 - TAG
#   $5 - EXPERIMENT_ID
#   $6 - STATUS (e.g., "training")
#   $7 - CHECKPOINT (e.g., "best_inference_ckpt")
#   $8 - PRIORITY (e.g., "normal")
#   $9 - MIN_RUNTIME (e.g., "--min-runtime 8h")
#   $10 - GIT_BRANCH
# Example: append_to_experiments_file "$EXPERIMENT_DIR" "$CONFIG_SUBDIR" "$JOB_GROUP" "$TAG" "$EXPERIMENT_ID" "training" "best_inference_ckpt" "normal" "--min-runtime 8h" "$GIT_BRANCH"
append_to_experiments_file() {
    local EXPERIMENT_DIR="$1"
    local CONFIG_SUBDIR="$2"
    local JOB_GROUP="$3"
    local TAG="$4"
    local EXPERIMENT_ID="$5"
    local STATUS="$6"
    local CHECKPOINT="$7"
    local PRIORITY="$8"
    local PREEMPTIBLE_FLAG="$9"
    local GIT_BRANCH="${10}"

    append_rows_to_experiments_file "$EXPERIMENT_DIR" "$CONFIG_SUBDIR" "$GIT_BRANCH" \
        "${JOB_GROUP}|${TAG}|${EXPERIMENT_ID}|${STATUS}|${CHECKPOINT}|${PRIORITY}|${PREEMPTIBLE_FLAG}"
}

# Append rows to experiments.txt as one blank-line-separated block, creating the
# file with its header if missing, and commit
# Args: EXPERIMENT_DIR CONFIG_SUBDIR GIT_BRANCH ROW [ROW ...]
append_rows_to_experiments_file() {
    local EXPERIMENT_DIR="$1"
    local CONFIG_SUBDIR="$2"
    local GIT_BRANCH="$3"
    shift 3

    local REPO_ROOT=$(git rev-parse --show-toplevel)
    local EXPERIMENTS_FILE="$REPO_ROOT/$EXPERIMENT_DIR/$CONFIG_SUBDIR/experiments.txt"

    if [[ ! -f "$EXPERIMENTS_FILE" ]]; then
        input_header EXPERIMENTS_COLUMNS > "$EXPERIMENTS_FILE"
    fi

    { echo;
      printf '%s\n' "$@";
    } >> "$EXPERIMENTS_FILE"

    git_commit_and_push "$EXPERIMENTS_FILE" \
        "Update ${EXPERIMENT_DIR}/${CONFIG_SUBDIR}/experiments.txt" \
        "$GIT_BRANCH"
}

# Print one experiments.txt row from <header name>=<value> pairs; columns not
# named are blank
# Usage: experiments_row group=G tag=T status=wait_x n_gpus=1
experiments_row() {
    local COLUMN NAME PAIR VALUE FIELDS=()
    for COLUMN in "${EXPERIMENTS_COLUMNS[@]}"; do
        NAME="${COLUMN%%:*}"
        VALUE=""
        for PAIR in "$@"; do
            if [[ "${PAIR%%=*}" == "$NAME" ]]; then
                VALUE="${PAIR#*=}"
            fi
        done
        FIELDS+=("$VALUE")
    done
    local IFS='|'
    echo "${FIELDS[*]}"
}

# Print the wait_<tag> rows of one submitted training, one per
# EVAL_CONFIG_TAGS x EVAL_CHECKPOINTS entry (checkpoints vary fastest), each
# carrying the training's experiment ID
# Args: JOB_GROUP TAG EXPERIMENT_ID
eval_wait_rows() {
    local JOB_GROUP="$1" TAG="$2" EXPERIMENT_ID="$3" CONFIG_TAG CHECKPOINT
    for CONFIG_TAG in "${EVAL_CONFIG_TAGS[@]}"; do
        for CHECKPOINT in "${EVAL_CHECKPOINTS[@]}"; do
            experiments_row group="$JOB_GROUP" tag="$TAG" experiment_id="$EXPERIMENT_ID" \
                status="wait_${CONFIG_TAG}" checkpoint="$CHECKPOINT" \
                priority="$EVAL_PRIORITY" cluster="$EVAL_CLUSTER" \
                min_runtime="$EVAL_WAIT_MIN_RUNTIME" n_gpus="$EVAL_WAIT_N_GPUS"
        done
    done
}

# Record a submitted training in experiments.txt: with --eval-config-dir, its
# wait_<tag> rows and no training row; otherwise one training row. Dry runs
# print the wait_<tag> rows instead of appending them.
# Args: EXPERIMENT_DIR CONFIG_SUBDIR JOB_GROUP TAG EXPERIMENT_ID GIT_BRANCH
record_training_with_dry_run() {
    local EXPERIMENT_DIR="$1" CONFIG_SUBDIR="$2" JOB_GROUP="$3" TAG="$4"
    local EXPERIMENT_ID="$5" GIT_BRANCH="$6"

    if [[ -z "${EVAL_CONFIG_DIR:-}" ]]; then
        append_to_experiments_file_with_dry_run "$EXPERIMENT_DIR" "$CONFIG_SUBDIR" "$JOB_GROUP" "$TAG" \
            "$EXPERIMENT_ID" "training" "best_inference_ckpt" "normal" "--min-runtime $DEFAULT_MIN_RUNTIME" "$GIT_BRANCH"
        return
    fi

    local ROW ROWS=()
    while IFS= read -r ROW; do
        ROWS+=("$ROW")
    done < <(eval_wait_rows "$JOB_GROUP" "$TAG" "$EXPERIMENT_ID")
    if [[ "$DRY_RUN" == "true" ]]; then
        echo "    experiments.txt rows:"
        printf '      %s\n' "${ROWS[@]}"
    else
        append_rows_to_experiments_file "$EXPERIMENT_DIR" "$CONFIG_SUBDIR" "$GIT_BRANCH" "${ROWS[@]}"
    fi
}

# Initialize script environment variables
# Sets up REPO_ROOT, GIT_BRANCH, and BEAKER_USERNAME
# These are commonly needed by all wrapper scripts
# Example: init_script_environment
init_script_environment() {
    REPO_ROOT=$(git rev-parse --show-toplevel)
    GIT_BRANCH=$(git rev-parse --abbrev-ref HEAD)
    BEAKER_USERNAME=$(get_beaker_username)
    WANDB_USERNAME=${WANDB_USERNAME:-${BEAKER_USERNAME}}

    # Export so they're available to callers
    export REPO_ROOT
    export GIT_BRANCH
    export BEAKER_USERNAME
    export WANDB_USERNAME
}

# Parse dry-run flag from arguments
# Sets global DRY_RUN variable (true/false)
# Usage: parse_dry_run_flag "$@"
parse_dry_run_flag() {
    DRY_RUN=false
    for arg in "$@"; do
        if [[ "$arg" == "--dry-run" ]]; then
            DRY_RUN=true
            break
        fi
    done
    export DRY_RUN
}

# Newline-separated "<config>|<overrides>" keys already validated this run
VALIDATED_CONFIGS=""

# Validate a config; in dry-run mode, only the first row with a given config and overrides
# Args: VALIDATE_MODULE CONFIG_TYPE CONFIG_PATH_REL [OVERRIDE ...]
# Usage: validate_config_once "$FME_MODULE_VALIDATE" evaluator "$CONFIG_PATH_REL" "${OVERRIDE_ARGV[@]}"
validate_config_once() {
    local MODULE="$1" CONFIG_TYPE="$2" CONFIG="$3"
    shift 3
    local KEY="${CONFIG}|$*"

    if [[ "$DRY_RUN" == "true" ]] && grep -qxF -- "$KEY" <<<"$VALIDATED_CONFIGS"; then
        echo "    (already validated: ${CONFIG})"
        return 0
    fi
    python -m "$MODULE" --config_type "$CONFIG_TYPE" "$CONFIG" --override "$@" || return
    VALIDATED_CONFIGS+="${KEY}"$'\n'
}

# Parse --config-dir argument from arguments
# Sets global CONFIG_DIR_OVERRIDE variable (empty when the flag is absent)
# Usage: parse_config_dir_arg "$@"
parse_config_dir_arg() {
    CONFIG_DIR_OVERRIDE=""
    while [[ $# -gt 0 ]]; do
        case $1 in
            --config-dir)
                if [[ $# -lt 2 ]]; then
                    echo "Error: --config-dir requires a path argument" >&2
                    exit 1
                fi
                CONFIG_DIR_OVERRIDE="$2"
                shift 2
                ;;
            *)
                # Unknown option - let the caller handle it
                shift
                ;;
        esac
    done
    export CONFIG_DIR_OVERRIDE
}

# Resolve the repo-root-relative directory the config yaml is read from
# Args: $1 = EXPERIMENT_DIR, $2 = CONFIG_SUBDIR, $3 = CONFIG_DIR_OVERRIDE (may be empty),
#       $4 = flag named in error messages (default --config-dir)
# Requires REPO_ROOT, so call after init_script_environment
# Outputs: repo-root-relative directory to stdout
#
# An absolute override is taken as given, a relative one is resolved against
# REPO_ROOT, matching how <experiment_dir> is already interpreted. gantry uploads
# the repository and runs the job from its root, so a config directory outside
# REPO_ROOT is invisible to the job and is rejected here instead of failing on
# the cluster.
resolve_config_dir() {
    local EXPERIMENT_DIR="$1"
    local CONFIG_SUBDIR="$2"
    local OVERRIDE="${3:-}"
    local FLAG="${4:---config-dir}"

    if [[ -z "$OVERRIDE" ]]; then
        echo "${EXPERIMENT_DIR}/${CONFIG_SUBDIR}"
        return
    fi

    local CANDIDATE="$OVERRIDE"
    if [[ "$CANDIDATE" != /* ]]; then
        CANDIDATE="$REPO_ROOT/$CANDIDATE"
    fi

    if [[ ! -d "$CANDIDATE" ]]; then
        echo "Error: ${FLAG} is not a directory: $OVERRIDE" >&2
        exit 1
    fi

    # `cd ... && pwd -P` rather than `realpath`, which is absent on stock macOS.
    # It also collapses ../ segments, so an override climbing out of the
    # repository is caught by the containment check below.
    local RESOLVED ROOT_RESOLVED
    RESOLVED=$(cd "$CANDIDATE" && pwd -P)
    ROOT_RESOLVED=$(cd "$REPO_ROOT" && pwd -P)

    if [[ "$RESOLVED" != "$ROOT_RESOLVED"/* ]]; then
        echo "Error: ${FLAG} must be inside the repository root ${ROOT_RESOLVED}; ${OVERRIDE} resolves to ${RESOLVED}" >&2
        exit 1
    fi

    echo "${RESOLVED#"${ROOT_RESOLVED}"/}"
}

# Parse --eval-config-dir, --eval-checkpoints, --eval-priority and
# --eval-cluster arguments from arguments
# Sets globals EVAL_CONFIG_DIR_OVERRIDE and EVAL_{CHECKPOINTS,PRIORITY,CLUSTER}_OVERRIDE
# (each empty when its flag is absent), and EVAL_{CHECKPOINTS,PRIORITY,CLUSTER}_GIVEN
# (1 when the flag is given, even with an empty value)
# Usage: parse_eval_config_dir_arg "$@"
parse_eval_config_dir_arg() {
    EVAL_CONFIG_DIR_OVERRIDE=""
    EVAL_CHECKPOINTS_OVERRIDE=""
    EVAL_CHECKPOINTS_GIVEN=""
    EVAL_PRIORITY_OVERRIDE=""
    EVAL_PRIORITY_GIVEN=""
    EVAL_CLUSTER_OVERRIDE=""
    EVAL_CLUSTER_GIVEN=""
    while [[ $# -gt 0 ]]; do
        case $1 in
            --eval-config-dir)
                if [[ $# -lt 2 ]]; then
                    echo "Error: --eval-config-dir requires a path argument" >&2
                    exit 1
                fi
                EVAL_CONFIG_DIR_OVERRIDE="$2"
                shift 2
                ;;
            --eval-checkpoints)
                if [[ $# -lt 2 ]]; then
                    echo "Error: --eval-checkpoints requires a comma-separated checkpoint list" >&2
                    exit 1
                fi
                EVAL_CHECKPOINTS_OVERRIDE="$2"
                EVAL_CHECKPOINTS_GIVEN=1
                shift 2
                ;;
            --eval-priority)
                if [[ $# -lt 2 ]]; then
                    echo "Error: --eval-priority requires a priority (${EVAL_PRIORITIES[*]})" >&2
                    exit 1
                fi
                EVAL_PRIORITY_OVERRIDE="$2"
                EVAL_PRIORITY_GIVEN=1
                shift 2
                ;;
            --eval-cluster)
                if [[ $# -lt 2 ]]; then
                    echo "Error: --eval-cluster requires a cluster" >&2
                    exit 1
                fi
                EVAL_CLUSTER_OVERRIDE="$2"
                EVAL_CLUSTER_GIVEN=1
                shift 2
                ;;
            *)
                shift
                ;;
        esac
    done
}

# Resolve --eval-config-dir and the evaluator config tags it holds:
# evaluator-config-<tag>.yaml -> <tag>, the inverse of evaluate.sh's
# run_<tag> -> evaluator-config-<tag>.yaml
# Requires REPO_ROOT, so call after init_script_environment
# Sets EVAL_CONFIG_DIR (repo-root-relative; empty without the flag), the
# EVAL_CONFIG_TAGS array, the EVAL_CHECKPOINTS array (--eval-checkpoints
# split on commas, else EVAL_WAIT_CHECKPOINT), and EVAL_PRIORITY / EVAL_CLUSTER
# (--eval-priority / --eval-cluster, else EVAL_WAIT_PRIORITY / EVAL_WAIT_CLUSTER);
# exits when the directory holds no evaluator config or a flag value is malformed
# Usage: resolve_eval_config_dir "$EXPERIMENT_DIR" "$CONFIG_SUBDIR"
resolve_eval_config_dir() {
    EVAL_CONFIG_DIR=""
    EVAL_CONFIG_TAGS=()
    EVAL_CHECKPOINTS=()
    EVAL_PRIORITY="$EVAL_WAIT_PRIORITY"
    EVAL_CLUSTER="$EVAL_WAIT_CLUSTER"
    if [[ -z "$EVAL_CONFIG_DIR_OVERRIDE" ]]; then
        local PAIR GIVEN
        for PAIR in checkpoints:EVAL_CHECKPOINTS_GIVEN priority:EVAL_PRIORITY_GIVEN \
            cluster:EVAL_CLUSTER_GIVEN; do
            GIVEN="${PAIR#*:}"
            if [[ -n "${!GIVEN}" ]]; then
                echo "Error: --eval-${PAIR%%:*} requires --eval-config-dir" >&2
                exit 1
            fi
        done
        return
    fi

    resolve_eval_checkpoints
    resolve_eval_priority_and_cluster

    EVAL_CONFIG_DIR=$(resolve_config_dir "$1" "$2" "$EVAL_CONFIG_DIR_OVERRIDE" --eval-config-dir) || exit 1

    local FILE NAME
    for FILE in "$REPO_ROOT/$EVAL_CONFIG_DIR"/evaluator-config-*.yaml; do
        [[ -f "$FILE" ]] || continue
        NAME="${FILE##*/evaluator-config-}"
        EVAL_CONFIG_TAGS+=("${NAME%.yaml}")
    done

    if [[ ${#EVAL_CONFIG_TAGS[@]} -eq 0 ]]; then
        echo "Error: --eval-config-dir holds no evaluator-config-<tag>.yaml: $EVAL_CONFIG_DIR_OVERRIDE" >&2
        exit 1
    fi
}

# Set EVAL_CHECKPOINTS from EVAL_CHECKPOINTS_OVERRIDE; exits on an empty,
# repeated, or non-[A-Za-z0-9_.] checkpoint name (no -, so that
# evaluate.sh's <group>-eval_<ckpt>-<tag> job names stay distinct)
resolve_eval_checkpoints() {
    if [[ -z "$EVAL_CHECKPOINTS_GIVEN" ]]; then
        EVAL_CHECKPOINTS=("$EVAL_WAIT_CHECKPOINT")
        return
    fi

    local CHECKPOINT SEEN=","
    IFS=, read -r -a EVAL_CHECKPOINTS <<<"$EVAL_CHECKPOINTS_OVERRIDE"
    # read drops one trailing empty field, so check the raw string too
    if [[ "$EVAL_CHECKPOINTS_OVERRIDE" == *, ]] || [[ ${#EVAL_CHECKPOINTS[@]} -eq 0 ]]; then
        echo "Error: --eval-checkpoints has an empty checkpoint name: $EVAL_CHECKPOINTS_OVERRIDE" >&2
        exit 1
    fi
    for CHECKPOINT in "${EVAL_CHECKPOINTS[@]}"; do
        if [[ ! "$CHECKPOINT" =~ ^[A-Za-z0-9_.]+$ ]]; then
            echo "Error: --eval-checkpoints names must be non-empty [A-Za-z0-9_.] (no -): '$CHECKPOINT' in $EVAL_CHECKPOINTS_OVERRIDE" >&2
            exit 1
        fi
        if [[ "$SEEN" == *",$CHECKPOINT,"* ]]; then
            echo "Error: --eval-checkpoints repeats $CHECKPOINT: $EVAL_CHECKPOINTS_OVERRIDE" >&2
            exit 1
        fi
        SEEN+="$CHECKPOINT,"
    done
}

# Succeeds when $1 equals one of the remaining arguments
# Usage: is_one_of "$VALUE" a b c
is_one_of() {
    local VALUE="$1" ITEM
    shift
    for ITEM in "$@"; do
        [[ "$VALUE" == "$ITEM" ]] && return 0
    done
    return 1
}

# Print the cluster names in node_caps.txt, one per line
node_caps_clusters() {
    awk -F'|' '/^#/ || $1 == "cluster" || NF < 2 { next } { print $1 }' \
        "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/node_caps.txt"
}

# Set EVAL_PRIORITY and EVAL_CLUSTER from --eval-priority / --eval-cluster when
# given; exits on a priority outside EVAL_PRIORITIES, or a cluster that is
# neither an EVAL_CLUSTER_ALIASES alias nor a node_caps.txt cluster ([ai2/]<name>)
resolve_eval_priority_and_cluster() {
    if [[ -n "$EVAL_PRIORITY_GIVEN" ]]; then
        if ! is_one_of "$EVAL_PRIORITY_OVERRIDE" "${EVAL_PRIORITIES[@]}"; then
            echo "Error: --eval-priority must be one of ${EVAL_PRIORITIES[*]}: '$EVAL_PRIORITY_OVERRIDE'" >&2
            exit 1
        fi
        EVAL_PRIORITY="$EVAL_PRIORITY_OVERRIDE"
    fi

    if [[ -n "$EVAL_CLUSTER_GIVEN" ]]; then
        local CLUSTERS=() NAME
        while IFS= read -r NAME; do
            CLUSTERS+=("$NAME")
        done < <(node_caps_clusters)
        if ! is_one_of "$EVAL_CLUSTER_OVERRIDE" "${EVAL_CLUSTER_ALIASES[@]}" &&
            ! is_one_of "${EVAL_CLUSTER_OVERRIDE#ai2/}" "${CLUSTERS[@]}"; then
            echo "Error: --eval-cluster must be one of ${EVAL_CLUSTER_ALIASES[*]} ${CLUSTERS[*]} (a cluster also as ai2/<name>; new clusters go in node_caps.txt): '$EVAL_CLUSTER_OVERRIDE'" >&2
            exit 1
        fi
        EVAL_CLUSTER="$EVAL_CLUSTER_OVERRIDE"
    fi
}

# gantry --min-runtime when a row leaves min_runtime blank. 0 is backfill-only.
DEFAULT_MIN_RUNTIME=8h

# Settings of the wait_<tag> rows written for --eval-config-dir; evaluate.sh
# reads them once the row is flipped to run_<tag>. EVAL_WAIT_CHECKPOINT is the
# checkpoint when --eval-checkpoints is absent; EVAL_WAIT_PRIORITY and
# EVAL_WAIT_CLUSTER (blank = build_cluster_args default) when --eval-priority /
# --eval-cluster are absent.
EVAL_WAIT_CHECKPOINT=best_inference_ckpt
EVAL_WAIT_PRIORITY=high
EVAL_WAIT_CLUSTER=""
# Values --eval-priority accepts (gantry --priority) and the CLUSTER aliases of
# build_cluster_args that --eval-cluster accepts besides node_caps.txt clusters
EVAL_PRIORITIES=(low normal high urgent)
EVAL_CLUSTER_ALIASES=(h100 a100 b200 a100+h100 jupiter+titan)
EVAL_WAIT_MIN_RUNTIME="--min-runtime $DEFAULT_MIN_RUNTIME"
EVAL_WAIT_N_GPUS=1

# pretraining.txt {ocean,atmos}_ckpt_type value for a component trained from random weights
RANDOM_INIT_CKPT_TYPE=none

# Input-file columns, in file order, as <header name>:<variable parse_row sets>.
# The single source for each file's header and for how its rows are parsed.
TRAINING_COLUMNS=(
    group:GROUP tag:TAG skip_or_train:STATUS priority:PRIORITY cluster:CLUSTER
    n_gpus:N_GPUS shared_mem:SHARED_MEM retries:RETRIES workspace:WORKSPACE
    override_args:OVERRIDE_ARGS min_runtime:MIN_RUNTIME
)
PRETRAINING_COLUMNS=(
    group:GROUP tag:TAG ocean_project:OCEAN_PROJECT ocean_wandb_id:OCEAN_WANDB_ID
    ocean_ckpt_type:OCEAN_CKPT atmos_project:ATMOS_PROJECT
    atmos_wandb_id:ATMOS_WANDB_ID atmos_ckpt_type:ATMOS_CKPT
    skip_or_train:STATUS priority:PRIORITY cluster:CLUSTER n_gpus:N_GPUS
    shared_mem:SHARED_MEM retries:RETRIES workspace:WORKSPACE
    override:OVERRIDE_ARGS min_runtime:MIN_RUNTIME
    results_dataset_ocean:EXISTING_RESULTS_OCEAN_DATASET
    results_dataset_atmos:EXISTING_RESULTS_ATMOS_DATASET
)
FINETUNING_COLUMNS=(
    group:GROUP tag:TAG wandb_project:WANDB_PROJECT wandb_id:WANDB_ID
    ckpt_type:CKPT_TYPE skip_or_train:STATUS priority:PRIORITY cluster:CLUSTER
    n_gpus:N_GPUS shared_mem:SHARED_MEM retries:RETRIES workspace:WORKSPACE
    override:OVERRIDE_ARGS results_dataset:EXISTING_RESULTS_DATASET
    min_runtime:MIN_RUNTIME
)
RESUMING_COLUMNS=(
    group:GROUP tag:TAG wandb_project:WANDB_PROJECT wandb_id:WANDB_ID
    skip_or_train:STATUS priority:PRIORITY cluster:CLUSTER n_gpus:N_GPUS
    shared_mem:SHARED_MEM retries:RETRIES workspace:WORKSPACE
    override:OVERRIDE_ARGS results_dataset:EXISTING_RESULTS_DATASET
    results_dataset_ocean:EXISTING_RESULTS_OCEAN_DATASET
    results_dataset_atmos:EXISTING_RESULTS_ATMOS_DATASET
    min_runtime:MIN_RUNTIME config:CONFIG
)
EXPERIMENTS_COLUMNS=(
    group:JOB_GROUP tag:TAG experiment_id:EXPER_ID status:STATUS checkpoint:CKPT
    priority:PRIORITY min_runtime:MIN_RUNTIME override:OVERRIDE_ARGS
    results_dataset:EXISTING_RESULTS_DATASET workspace:WORKSPACE cluster:CLUSTER
    ocean_results_dataset:EXISTING_RESULTS_OCEAN_DATASET
    atmos_results_dataset:EXISTING_RESULTS_ATMOS_DATASET shared_mem:SHARED_MEM
    n_gpus:N_GPUS segments:SEGMENTS
)

# Print the header line for an input file
# Args: $1 = name of a *_COLUMNS array
# Usage: input_header EXPERIMENTS_COLUMNS
input_header() {
    local REF="$1[@]"
    local COLUMNS=("${!REF}")
    local NAMES=("${COLUMNS[@]%%:*}")
    local IFS='|'
    echo "${NAMES[*]}"
}

# Set each column's variable from a pipe-delimited row; missing fields are empty
# Args: $1 = row, $2 = name of a *_COLUMNS array
# Usage: parse_row "$LINE" TRAINING_COLUMNS
parse_row() {
    local REF="$2[@]"
    local COLUMNS=("${!REF}")
    local FIELDS I
    IFS='|' read -r -a FIELDS <<< "$1"
    for I in "${!COLUMNS[@]}"; do
        printf -v "${COLUMNS[$I]#*:}" '%s' "${FIELDS[$I]:-}"
    done
}

# Succeeds for a job row; fails for the header, blank lines, and # comments
# Args: $1 = LINE
# Usage: is_job_row "$LINE" || continue
is_job_row() {
    local LINE="$1"
    [[ -n "${LINE//[[:space:]]/}" ]] || return 1
    [[ ! "$LINE" =~ ^[[:space:]]*# ]] || return 1
    [[ "${LINE%%|*}" != "group" ]]
}

# Print dry-run header
print_dry_run_header() {
    if [[ "$DRY_RUN" == "true" ]]; then
        echo "========================================"
        echo "DRY RUN MODE - No jobs will be launched"
        echo "========================================"
        echo
        echo "Environment:"
        echo "  Repository Root: $REPO_ROOT"
        echo "  Git Branch: $GIT_BRANCH"
        echo "  Beaker Username: $BEAKER_USERNAME"
        if [[ -n "${EVAL_CONFIG_DIR:-}" ]]; then
            echo "  Eval Config Directory: $EVAL_CONFIG_DIR"
            echo "  Eval Config Tags: ${EVAL_CONFIG_TAGS[*]}"
            if [[ -n "$EVAL_CHECKPOINTS_GIVEN" ]]; then
                echo "  Eval Checkpoints: ${EVAL_CHECKPOINTS[*]}"
            fi
            if [[ -n "$EVAL_PRIORITY_GIVEN" ]]; then
                echo "  Eval Priority: $EVAL_PRIORITY"
            fi
            if [[ -n "$EVAL_CLUSTER_GIVEN" ]]; then
                echo "  Eval Cluster: $EVAL_CLUSTER"
            fi
        fi
        print_stats_config
        echo
    fi
}

# Print detailed job info for first job
print_detailed_job_info() {
    echo "----------------------------------------"
    echo "JOB: $JOB_NAME (DETAILED)"
    echo "----------------------------------------"
    echo "Parsed Fields:"
    echo "  GROUP: $GROUP"
    echo "  TAG: ${TAG:-(empty)}"
    echo "  STATUS: $STATUS"
    echo "  PRIORITY: $PRIORITY"
    echo "  CLUSTER: ${CLUSTER:-(default: H100 clusters)}"
    echo "  N_GPUS: $N_GPUS"
    echo "  SHARED_MEM: $SHARED_MEM"
    echo "  RETRIES: $RETRIES"
    echo "  MIN_RUNTIME: ${MIN_RUNTIME:-$DEFAULT_MIN_RUNTIME}"
    echo "  WORKSPACE: $WORKSPACE"
    echo "  OVERRIDE_ARGS: ${OVERRIDE_ARGS:-(none)}"
    echo
    echo "Computed Values:"
    echo "  Job Name: $JOB_NAME"
    echo "  Job Group: $JOB_GROUP"
    echo "  Config Path: ${CONFIG_PATH_REL:-${CONFIG_PATH}}"
    echo "  FME Module: $FME_MODULE"
    echo
}

# Print condensed job summary for subsequent jobs
# Args: JOB_NAME, CONFIG_PATH, CLUSTER, N_GPUS, SHARED_MEM, PRIORITY
print_condensed_job_info() {
    local JOB_NAME="$1"
    local CONFIG_PATH="$2"
    local CLUSTER="$3"
    local N_GPUS="$4"
    local SHARED_MEM="$5"
    local PRIORITY="$6"

    printf "  - %-50s | %s | GPUs: %2s | Mem: %7s | Priority: %-8s | Cluster: %s\n" \
        "$JOB_NAME" "$CONFIG_PATH" "$N_GPUS" "$SHARED_MEM" "$PRIORITY" "${CLUSTER:-(default)}"
}

# Wrapper for gantry job that respects dry-run mode
# Returns mock experiment ID in dry-run mode
run_gantry_training_job_with_dry_run() {
    if [[ "$DRY_RUN" == "true" ]]; then
        # Return mock experiment ID
        echo "01234567890abcdef"
    else
        run_gantry_training_job "$@"
    fi
}

# Submission bookkeeping, used to report what made it to beaker if one of the
# submissions in a loop fails.
SUBMITTED_JOB_NAMES=()
SUBMITTED_EXPERIMENT_IDS=()

# Report the jobs submitted so far. With a FAILED_JOB_NAME, reports it as the
# submission that stopped the loop.
# Args: [FAILED_JOB_NAME]
print_submission_report() {
    local FAILED_JOB_NAME="${1:-}"
    local i

    echo
    echo "----------------------------------------"
    if [[ -n "$FAILED_JOB_NAME" ]]; then
        echo "SUBMISSION FAILED"
    else
        echo "SUBMITTED"
    fi
    echo "----------------------------------------"
    if [[ ${#SUBMITTED_JOB_NAMES[@]} -eq 0 ]]; then
        echo "Submitted: none"
    else
        echo "Submitted (${#SUBMITTED_JOB_NAMES[@]}):"
        for i in "${!SUBMITTED_JOB_NAMES[@]}"; do
            printf "  - %-60s %s\n" "${SUBMITTED_JOB_NAMES[$i]}" "${SUBMITTED_EXPERIMENT_IDS[$i]}"
        done
    fi
    if [[ -n "$FAILED_JOB_NAME" ]]; then
        echo "Failed: ${FAILED_JOB_NAME}"
        echo "  no beaker experiment ID returned; nothing appended to experiments.txt"
        echo "Any remaining jobs in the input file were not submitted."
    fi
    echo "----------------------------------------"
}

# Print the end-of-run submission report; dry runs get print_dry_run_summary
# instead.
print_submission_summary() {
    if [[ "$DRY_RUN" != "true" ]]; then
        print_submission_report
    fi
}

# Guard against a failed beaker submission: gantry's exit status is masked by the
# pipeline that extracts the experiment ID, so an empty ID is the failure signal.
# Records the submission on success; reports and exits 1 on failure.
# Args: EXPERIMENT_ID, JOB_NAME
require_experiment_id() {
    local EXPERIMENT_ID="$1"
    local JOB_NAME="$2"

    if [[ -z "$EXPERIMENT_ID" ]]; then
        print_submission_report "$JOB_NAME"
        exit 1
    fi

    SUBMITTED_JOB_NAMES+=("$JOB_NAME")
    SUBMITTED_EXPERIMENT_IDS+=("$EXPERIMENT_ID")
}

# Wrapper for git operations that respects dry-run mode
git_commit_and_push_with_dry_run() {
    if [[ "$DRY_RUN" != "true" ]]; then
        git_commit_and_push "$@"
    fi
}

# Wrapper for appending to experiments.txt that respects dry-run mode
append_to_experiments_file_with_dry_run() {
    if [[ "$DRY_RUN" != "true" ]]; then
        append_to_experiments_file "$@"
    fi
}

# Print dry-run summary at the end
# Args: TOTAL_JOBS, PROCESSED_JOBS, SKIPPED_JOBS
print_dry_run_summary() {
    if [[ "$DRY_RUN" == "true" ]]; then
        echo
        echo "----------------------------------------"
        echo "SUMMARY"
        echo "----------------------------------------"
        echo "Total Jobs in File: $1"
        echo "  - Will Process: $2 (STATUS=train)"
        echo "  - Will Skip: $3 (STATUS!=train)"
        echo
        echo "Actions that WOULD be taken:"
        echo "  - Launch $2 gantry jobs"
        echo "  - Commit $2 config files to git"
        if [[ -n "${EVAL_CONFIG_DIR:-}" ]]; then
            local ROWS_PER_JOB=$(( ${#EVAL_CONFIG_TAGS[@]} * ${#EVAL_CHECKPOINTS[@]} ))
            echo "  - Append $(( $2 * ROWS_PER_JOB )) wait_<tag> entries to experiments.txt (${ROWS_PER_JOB} per job; no training entries)"
        else
            echo "  - Append $2 entries to experiments.txt"
        fi
        echo "  - Push git commits to branch: $GIT_BRANCH"
        echo
        echo "========================================"
        echo "DRY RUN COMPLETE - No changes were made"
        echo "========================================"
    fi
}
