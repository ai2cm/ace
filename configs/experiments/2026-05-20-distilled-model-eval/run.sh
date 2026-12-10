#!/bin/bash
# Evaluate distilled student checkpoints on the holdout year (2023) against
# X-SHiELD AMIP 3 km ground truth.
#
# Usage: ./run.sh <model> [--student-ckpt <path>] [--steps <N>] \
#            [--region <region>] [--suffix <suffix>] \
#            [--priority <p>] [--min-runtime <t>] [--dry-run]
#   model:    student | dmd2 | fdistill | fdistill-best-crps | hirov1 | all
#             student: any student checkpoint, given by --student-ckpt. The
#             other models are earlier students kept in Beaker datasets.
#   --student-ckpt: checkpoint for model=student, either
#             <dataset>:<path in dataset>  a Beaker dataset, such as a training
#                 job's results dataset, mounted read-only at /student; e.g.
#                 01KRYPVQ3Z5YWQWND9X680GBMD:dmd2_student.ckpt or
#                 <id>:fastgen/<run>/student_checkpoints/best_student_tail.ckpt
#             /climate-default/<path>  a checkpoint on Weka (the proxy mounts
#                 the top-level folder named here).
#   --steps:  student generation steps (default 2, from the config). Match the
#             run's ACE_STUDENT_STEPS.
#   --region: conus (default) | maritime-continent
#             dmd2, fdistill-best-crps and all support conus only.
#   --suffix: suffix appended to the job name; use it to tell student
#             evaluations apart.
#   --priority: low | normal | high (default normal).
#   --min-runtime: guaranteed runtime before preemption (default 2h; 0 =
#             fully preemptible).
#   --dry-run: print the gantry request without submitting it.
#
# Submits through the agent-VM gantry proxy, which sets the workspace and
# budget. Set WANDB_USERNAME in the environment to attribute the W&B run.

set -e

REPO_ROOT=$(git rev-parse --show-toplevel)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPT_PATH="${SCRIPT_DIR#$REPO_ROOT/}"

cd $REPO_ROOT

NGPU=4
# The distillation image is deps-only plus FastGen, rebuilt with the current
# dependencies; the evaluator itself does not need FastGen.
IMAGE="$(cat $REPO_ROOT/latest_distillation_image.txt)"
DATASET_DMD2=01KRYPVQ3Z5YWQWND9X680GBMD
DATASET_FDISTILL=01KT25011Z8TZ08X1NFKD53RD1
DATASET_HIROV1=01KNM6H3JB1ZNS76HX17AAZRF7

usage() {
    echo "Usage: $0 <student|dmd2|fdistill|fdistill-best-crps|hirov1|all>" \
         "[--student-ckpt <path>] [--steps <N>] [--region <region>]" \
         "[--suffix <suffix>] [--priority <p>] [--min-runtime <t>] [--dry-run]"
    exit 1
}

WANDB_USER_FLAGS=()
if [[ -n "${WANDB_USERNAME:-}" ]]; then
    WANDB_USER_FLAGS=(--env WANDB_USERNAME=$WANDB_USERNAME)
fi

# run_eval <model> <config> [--dataset <mount>]
run_eval() {
    local model="$1"
    local config="$2"
    shift 2
    local dataset_flags=("$@")

    local job_name="evaluate-distilled-${model}-xshield-amip-100km-to-3km-${REGION}${SUFFIX}"

    gantry run \
        "${DRY_RUN_FLAGS[@]}" \
        --name "$job_name" \
        --description "Evaluate distilled model ${model} on ${REGION} holdout year 2023" \
        --priority "$PRIORITY" \
        --min-runtime "$MIN_RUNTIME" \
        --cluster ai2/titan \
        --beaker-image "$IMAGE" \
        "${WANDB_USER_FLAGS[@]}" \
        --env WANDB_NAME="$job_name" \
        --env WANDB_JOB_TYPE=inference \
        --env-secret WANDB_API_KEY=wandb-api-key-ai2cm-sa \
        "${dataset_flags[@]}" \
        --weka climate-default:/climate-default \
        --gpus $NGPU \
        --shared-memory 400GiB \
        --system-python \
        --install "pip install --no-deps ." \
        -- torchrun --nproc_per_node $NGPU -m fme.downscaling.evaluator \
            "$SCRIPT_PATH/${config}" "${OVERRIDES[@]}"
}

MODEL="${1:-}"
[[ -z "$MODEL" ]] && usage
shift

REGION="conus"
SUFFIX=""
STUDENT_CKPT=""
STEPS=""
PRIORITY="normal"
MIN_RUNTIME="2h"
DRY_RUN_FLAGS=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --student-ckpt)
            STUDENT_CKPT="${2:?--student-ckpt requires a path}"
            shift 2
            ;;
        --steps)
            STEPS="${2:?--steps requires a value}"
            shift 2
            ;;
        --region)
            REGION="${2:?--region requires a value}"
            shift 2
            ;;
        --suffix)
            SUFFIX="-${2:?--suffix requires a value}"
            shift 2
            ;;
        --priority)
            PRIORITY="${2:?--priority requires a value}"
            shift 2
            ;;
        --min-runtime)
            MIN_RUNTIME="${2:?--min-runtime requires a value}"
            shift 2
            ;;
        --dry-run)
            DRY_RUN_FLAGS=(--dry-run)
            shift
            ;;
        *)
            echo "Unknown argument: $1" >&2
            usage
            ;;
    esac
done

if [[ "$MODEL" == "student" && -z "$STUDENT_CKPT" ]]; then
    echo "model=student requires --student-ckpt <dataset>:<path> or /climate-default/<path>" >&2
    exit 1
fi
if [[ "$MODEL" != "student" && -n "$STUDENT_CKPT" ]]; then
    echo "--student-ckpt is only used with model=student" >&2
    exit 1
fi
# Resolve --student-ckpt to the path the job sees, plus a dataset mount when
# it names a Beaker dataset. Weka paths are mounted by the proxy because they
# appear on the command line.
STUDENT_DATASET_FLAGS=()
STUDENT_CKPT_PATH=""
if [[ "$STUDENT_CKPT" == /climate-default/* ]]; then
    STUDENT_CKPT_PATH="$STUDENT_CKPT"
elif [[ "$STUDENT_CKPT" == /* ]]; then
    echo "--student-ckpt: a path must be under /climate-default;" \
         "for a Beaker dataset use <dataset>:<path in dataset>" >&2
    exit 1
elif [[ -n "$STUDENT_CKPT" ]]; then
    student_dataset="${STUDENT_CKPT%%:*}"
    student_path="${STUDENT_CKPT#*:}"
    student_path="${student_path#/}"
    if [[ "$STUDENT_CKPT" != *:* || -z "$student_dataset" || -z "$student_path" ]]; then
        echo "--student-ckpt: expected <dataset>:<path in dataset> or" \
             "/climate-default/<path>, got '$STUDENT_CKPT'" >&2
        exit 1
    fi
    STUDENT_DATASET_FLAGS=(--dataset "$student_dataset:/student")
    STUDENT_CKPT_PATH="/student/$student_path"
fi

OVERRIDES=()
if [[ -n "$STUDENT_CKPT_PATH" || -n "$STEPS" ]]; then
    OVERRIDES=(--override)
    [[ -n "$STUDENT_CKPT_PATH" ]] && OVERRIDES+=("model.checkpoint_path=$STUDENT_CKPT_PATH")
    [[ -n "$STEPS" ]] && OVERRIDES+=("model.model_updates.num_diffusion_generation_steps=$STEPS")
fi

case "$REGION" in
    conus)
        CONFIG_FDISTILL="config-fdistill.yaml"
        CONFIG_HIROV1="config-hirov1.yaml"
        ;;
    maritime-continent)
        CONFIG_FDISTILL="config-fdistill-maritime-continent.yaml"
        CONFIG_HIROV1="config-hirov1-maritime-continent.yaml"
        ;;
    *)
        echo "Unknown region: $REGION. Choose from: conus, maritime-continent" >&2
        usage
        ;;
esac

FDISTILL_MOUNT="$DATASET_FDISTILL:fastgen/ace-downscaling-distillation-fdistill-with-val-intended-recipe/student_checkpoints:/checkpoints"

case "$MODEL" in
    student)
        # The f-distill config with its checkpoint replaced; the student's
        # sampler settings (fastgen, --steps) come from the config.
        run_eval student "$CONFIG_FDISTILL" "${STUDENT_DATASET_FLAGS[@]}"
        ;;
    dmd2)
        [[ "$REGION" != "conus" ]] && { echo "dmd2 supports --region conus only" >&2; exit 1; }
        run_eval dmd2 config-dmd2.yaml --dataset "$DATASET_DMD2:/checkpoints"
        ;;
    fdistill)
        run_eval fdistill "$CONFIG_FDISTILL" --dataset "$FDISTILL_MOUNT"
        ;;
    fdistill-best-crps)
        [[ "$REGION" != "conus" ]] && { echo "fdistill-best-crps supports --region conus only" >&2; exit 1; }
        run_eval fdistill-best-crps config-fdistill-best-crps.yaml --dataset "$FDISTILL_MOUNT"
        ;;
    hirov1)
        run_eval hirov1 "$CONFIG_HIROV1" --dataset "$DATASET_HIROV1:checkpoints:/checkpoints"
        ;;
    all)
        [[ "$REGION" != "conus" ]] && { echo "'all' supports --region conus only" >&2; exit 1; }
        run_eval dmd2 config-dmd2.yaml --dataset "$DATASET_DMD2:/checkpoints"
        run_eval fdistill config-fdistill.yaml --dataset "$FDISTILL_MOUNT"
        run_eval fdistill-best-crps config-fdistill-best-crps.yaml --dataset "$FDISTILL_MOUNT"
        run_eval hirov1 config-hirov1.yaml --dataset "$DATASET_HIROV1:checkpoints:/checkpoints"
        ;;
    *)
        echo "Unknown model: $MODEL" >&2
        usage
        ;;
esac
