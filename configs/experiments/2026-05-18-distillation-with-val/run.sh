#!/bin/bash
# Distillation training with BestStudentCheckpointCallback enabled.
#
# Writes FastGen checkpoints and student_checkpoints/best_student*.ckpt (ACE
# format) under the job's AGENT_OUTPUT_DIR on Weka
# (/climate-default/agents/<owner>/<experiment>), which survives preemption and
# `gantry resume`, so a restarted job continues from its own checkpoints.
#
# Usage: ./run.sh <method> [--suffix <variant>] [--moe-teacher] \
#            [--expert <0|1>] [--student-steps <N>] \
#            [--disc-feature-depth <K> | --disc-feature-res <RES[,RES...]>]
#   method:      dmd2 | fdistill | scm
#   --suffix:    optional training-variant tag appended to JOB_NAME, e.g.
#                "1step" → ace-downscaling-distillation-fdistill-with-val-1step.
#                Useful when running multiple variants in parallel so each gets
#                a distinct wandb run name.
#   --moe-teacher: use the bundled multivariate MoE checkpoint
#                (01KTCHVDHY0SATWH9E0AW2PDS6 / bundled_moe_multivariate.ckpt)
#                as the teacher instead of the default single-model checkpoint.
#                Note: DMD2 + MoE teacher requires additional discriminator
#                wiring via the primary expert; fdistill/scm are fully supported.
#   --expert:    per-expert distillation (requires --moe-teacher). Distil a
#                single expert in-domain over its own sigma range, no dispatch:
#                  0 = low-noise  Student-Lo, sigma [0.005, 200], val=lo_renoise
#                  1 = high-noise Student-Hi, sigma [200, 2000], val=hi_cascade
#                Expert 1 validates end-to-end through a frozen Lo student, so it
#                requires --frozen-lo <dataset> (train Lo first). The sigma=200
#                boundary is taken from the Hi student's own sigma_min.
#   --frozen-lo: the trained Student-Lo checkpoint folder for expert-1
#                hi_cascade validation: either a Weka path (Lo runs write to
#                their AGENT_OUTPUT_DIR, e.g.
#                /climate-default/agents/<owner>/<experiment>/fastgen/<run>/student_checkpoints)
#                or, for older runs, a Beaker dataset id mounted at /frozen_lo.
#   --frozen-lo-path: filename of the Lo checkpoint within --frozen-lo
#                (default best_student.ckpt).
#   --student-steps: override ACE_STUDENT_STEPS (student denoising steps).
#                Lo: try 1 vs 2; Hi: 1.
#   --gan-r1:    R1 discriminator regularization weight (ACE_GAN_R1_REG_WEIGHT;
#                fdistill only). Off by default; the standard fix for the
#                disc-winning PRMSL spectral collapse (see MOE_DISTILLATION_STATUS.md).
#   --gan-weight: generator GAN loss weight (ACE_GAN_LOSS_WEIGHT_GEN; default 1e-3).
#                Lower to let forward-KL carry more of the signal.
#   --lr-decay-steps: linearly decay all three LRs to ~5% over N iters and cap
#                max_iter at N (ACE_LR_DECAY_STEPS). 0/unset = constant LR.
#   --disc-feature-depth: encoder level the GAN discriminator taps, as an offset
#                toward finer resolution from the deepest/bottleneck level
#                (ACE_DISC_FEATURE_DEPTH; default 0 = bottleneck/coarsest). Raise
#                to move the policed spectral band finer (candidate fix for the
#                coarse-PRMSL GAN damage). Resolved (res, channels) print at launch.
#   --disc-feature-res: comma-separated encoder resolutions the GAN discriminator
#                taps, one head per level, e.g. 32,64 (ACE_DISC_FEATURE_RES).
#                Each head is sized to its level's channel count. Single-model
#                teacher only (refused with --moe-teacher); mutually exclusive
#                with --disc-feature-depth. Resolved levels print at launch.
#   --spectral-weight: overall weight of the auxiliary spectral-matching loss
#                (ACE_SPECTRAL_LOSS_WEIGHT; fdistill only). 0/unset = off, method
#                unchanged. Matches the student's zonal power spectrum to the
#                teacher's — a gentler way to restore high-k energy than the GAN.
#   --spectral-band-gamma: high-wavenumber emphasis for the spectral loss
#                (ACE_SPECTRAL_BAND_GAMMA; default 0 = match all wavenumbers
#                equally). Larger concentrates on the small-scale tail.
#   --spectral-min-wavenumber: exclude wavenumbers below this index from the
#                spectral loss (ACE_SPECTRAL_MIN_WAVENUMBER; default 0 = all), so
#                it does not spend budget on large scales f-distill already gets.
#   --early-stop-patience: stop training after this many consecutive validations
#                with no improvement in the spectral selector's rolling-median
#                val/spec_mae_mean (ACE_EARLY_STOP_PATIENCE; default 0/unset =
#                off, run to max_iter). The best_student_spec.ckpt selector is
#                always active regardless; this only adds the training halt.
#   --spec-patience-window: window (in validations) of the rolling median used by
#                the spectral and density selectors and their early-stop
#                improvement checks (ACE_SPEC_PATIENCE_WINDOW; default 5).
#   --density-selector: also save best_student_density.ckpt, selected by the
#                lowest rolling median of val/density_dev (PRATEsfc 50-600
#                mm/day band mass fractions vs teacher); a new best also resets
#                early stopping (ACE_DENSITY_SELECTOR; off by default).
#   --priority:  Beaker priority: low | normal | high (default normal, so sweeps
#                do not crowd out teammates). urgent needs an owner grant.
#   --min-runtime: guaranteed runtime before the job may be preempted (default
#                8h, matching current team jobs). 0 = fully preemptible. Jobs
#                auto-resume after preemption.
#   --ngpu:      GPUs per job (default 4). The global batch stays 16; FastGen
#                makes it up with gradient accumulation on fewer GPUs.
#   --fastgen-opt: FastGen config override as key=value, appended after the
#                '-' separator; repeatable, e.g. --fastgen-opt trainer.max_iter=260.
#   --dry-run:   print the gantry request without submitting it.
#
# Submits through the agent-VM gantry proxy, which sets the workspace and
# budget. Set WANDB_USERNAME in the environment to attribute the W&B run.

set -e

METHOD="${1:?Usage: $0 <dmd2|fdistill|scm> [--suffix <variant>] [--moe-teacher] [--expert <0|1>] [--student-steps <N>]}"
shift

SUFFIX=""
MOE_TEACHER=false
EXPERT=""
STUDENT_STEPS=""
GAN_R1=""
GAN_WEIGHT=""
LR_DECAY_STEPS=""
DISC_FEATURE_DEPTH=""
DISC_FEATURE_RES=""
SPECTRAL_WEIGHT=""
SPECTRAL_BAND_GAMMA=""
SPECTRAL_MIN_WAVENUMBER=""
EARLY_STOP_PATIENCE=""
SPEC_PATIENCE_WINDOW=""
DENSITY_SELECTOR=false
FROZEN_LO_DATASET=""
FROZEN_LO_PATH="best_student.ckpt"
PRIORITY="normal"
MIN_RUNTIME="8h"
NGPU=4
FASTGEN_OPTS=()
DRY_RUN_FLAGS=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --priority)
            PRIORITY="$2"
            shift 2
            ;;
        --min-runtime)
            MIN_RUNTIME="$2"
            shift 2
            ;;
        --ngpu)
            NGPU="${2:?--ngpu requires a value}"
            shift 2
            ;;
        --fastgen-opt)
            FASTGEN_OPTS+=("${2:?--fastgen-opt requires key=value}")
            shift 2
            ;;
        --dry-run)
            DRY_RUN_FLAGS=(--dry-run)
            shift
            ;;
        --suffix)
            SUFFIX="${2:?--suffix requires a value}"
            shift 2
            ;;
        --moe-teacher)
            MOE_TEACHER=true
            shift
            ;;
        --expert)
            EXPERT="${2:?--expert requires 0 or 1}"
            shift 2
            ;;
        --frozen-lo)
            FROZEN_LO_DATASET="${2:?--frozen-lo requires a Weka path or Beaker dataset id}"
            shift 2
            ;;
        --frozen-lo-path)
            FROZEN_LO_PATH="${2:?--frozen-lo-path requires a value}"
            shift 2
            ;;
        --student-steps)
            STUDENT_STEPS="${2:?--student-steps requires a value}"
            shift 2
            ;;
        --gan-r1)
            GAN_R1="${2:?--gan-r1 requires a value}"
            shift 2
            ;;
        --gan-weight)
            GAN_WEIGHT="${2:?--gan-weight requires a value}"
            shift 2
            ;;
        --lr-decay-steps)
            LR_DECAY_STEPS="${2:?--lr-decay-steps requires a value}"
            shift 2
            ;;
        --disc-feature-depth)
            DISC_FEATURE_DEPTH="${2:?--disc-feature-depth requires a value}"
            shift 2
            ;;
        --disc-feature-res)
            DISC_FEATURE_RES="${2:?--disc-feature-res requires a value}"
            shift 2
            ;;
        --spectral-weight)
            SPECTRAL_WEIGHT="${2:?--spectral-weight requires a value}"
            shift 2
            ;;
        --spectral-band-gamma)
            SPECTRAL_BAND_GAMMA="${2:?--spectral-band-gamma requires a value}"
            shift 2
            ;;
        --spectral-min-wavenumber)
            SPECTRAL_MIN_WAVENUMBER="${2:?--spectral-min-wavenumber requires a value}"
            shift 2
            ;;
        --early-stop-patience)
            EARLY_STOP_PATIENCE="${2:?--early-stop-patience requires a value}"
            shift 2
            ;;
        --spec-patience-window)
            SPEC_PATIENCE_WINDOW="${2:?--spec-patience-window requires a value}"
            shift 2
            ;;
        --density-selector)
            DENSITY_SELECTOR=true
            shift
            ;;
        *)
            echo "Unknown arg: $1" >&2
            exit 1
            ;;
    esac
done

if [[ -n "$EXPERT" && "$MOE_TEACHER" != "true" ]]; then
    echo "--expert requires --moe-teacher" >&2
    exit 1
fi
if [[ -n "$DISC_FEATURE_RES" && "$MOE_TEACHER" == "true" ]]; then
    echo "--disc-feature-res supports a single-model teacher only (not --moe-teacher)" >&2
    exit 1
fi
if [[ -n "$DISC_FEATURE_RES" && -n "$DISC_FEATURE_DEPTH" ]]; then
    echo "--disc-feature-res and --disc-feature-depth are mutually exclusive" >&2
    exit 1
fi

case "$METHOD" in
    dmd2)
        CONFIG="fme/downscaling/distillation/configs/dmd2_baseline_spike.py"
        DESCRIPTION="ACE downscaling DMD2 distillation with val CRPS checkpoint"
        ;;
    fdistill)
        CONFIG="fme/downscaling/distillation/configs/fdistill_kl_spike.py"
        DESCRIPTION="ACE downscaling f-distill (forward-KL) with val CRPS checkpoint"
        ;;
    scm)
        CONFIG="fme/downscaling/distillation/configs/scm_spike.py"
        DESCRIPTION="ACE downscaling sCM distillation with val CRPS checkpoint"
        ;;
    *)
        echo "Unknown method: $METHOD. Choose from: dmd2, fdistill, scm" >&2
        exit 1
        ;;
esac

JOB_NAME="ace-downscaling-distillation-${METHOD}-with-val${SUFFIX:+-${SUFFIX}}"

# W&B attribution. `beaker account whoami` is unavailable through the
# agent-VM proxy, so take it from the environment when set.
WANDB_USER_FLAGS=()
if [[ -n "${WANDB_USERNAME:-}" ]]; then
    WANDB_USER_FLAGS=(--env WANDB_USERNAME=$WANDB_USERNAME)
fi
REPO_ROOT=$(git rev-parse --show-toplevel)
# Relative path from repo root to this script's directory — stable regardless
# of where the script is invoked from.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPT_PATH="${SCRIPT_DIR#$REPO_ROOT/}"

cd $REPO_ROOT

IMAGE="$(cat $REPO_ROOT/latest_distillation_image.txt)"

if [[ "$MOE_TEACHER" == "true" ]]; then
    # Bundled multivariate MoE teacher: precip + winds + pressure.
    TEACHER_DATASET=01KTCHVDHY0SATWH9E0AW2PDS6
    TEACHER_CKPT_FLAG="--teacher-moe-checkpoint /checkpoints/bundled_moe_multivariate.ckpt"
    JOB_NAME="${JOB_NAME}-moe-teacher"
    VAL_DATASET=/climate-default/2026-06-09-distillation-teacher-moe-multivar-val-dataset/conus_multivar_val_2023.zarr
    # MoE teacher training parameters: 4 output variables (u10/v10/PRMSL/
    # PRATEsfc), sigma ~ loguniform on [0.005, 2000], generated with 18
    # diffusion steps.  The spike configs read the ACE_* env vars.
    #
    # The MoE teacher has two experts split at sigma=200: a low-noise expert
    # [0.005, 200] and a high-noise expert [200, 2000].  ACE_SIGMA_MAX must be
    # the full schedule maximum (2000), not the expert boundary (200) -- the
    # student's inference sigma grid spans the full range, so its first
    # generation step starts near sigma=2000 and must be trained there.
    TEACHER_NUM_STEPS=18
    TEACHER_ENV_FLAGS=(
        --env ACE_C_OUT=4
        --env ACE_NOISE_DIST=loguniform
        --env ACE_SIGMA_MIN=0.005
        --env ACE_SIGMA_MAX=2000.0
    )

    # Per-expert distillation: restrict the teacher to one expert over its own
    # sigma range (no dispatch) and pick the matching validation mode.  The
    # boundaries match the bundled MoE teacher (expert 0 [0.005, 200], expert 1
    # [200, 2000]); ACE_SIGMA_MIN/MAX must equal the chosen expert's range so
    # training noise is sampled in-domain.
    if [[ -n "$EXPERT" ]]; then
        case "$EXPERT" in
            0) E_SIGMA_MIN=0.005; E_SIGMA_MAX=200.0;  E_VAL_MODE=lo_renoise ;;
            1) E_SIGMA_MIN=200.0; E_SIGMA_MAX=2000.0; E_VAL_MODE=hi_cascade
               if [[ -z "$FROZEN_LO_DATASET" ]]; then
                   echo "expert 1 (Student-Hi) uses hi_cascade validation, which "\
                        "requires a frozen Lo student: pass --frozen-lo "\
                        "<weka-dir|beaker-dataset-id> (holding the trained "\
                        "Student-Lo best_student.ckpt). Train Lo (expert 0) "\
                        "first." >&2
                   exit 1
               fi ;;
            *) echo "--expert must be 0 or 1, got $EXPERT" >&2; exit 1 ;;
        esac
        TEACHER_ENV_FLAGS=(
            --env ACE_C_OUT=4
            --env ACE_NOISE_DIST=loguniform
            --env ACE_SIGMA_MIN=$E_SIGMA_MIN
            --env ACE_SIGMA_MAX=$E_SIGMA_MAX
            --env ACE_EXPERT_INDEX=$EXPERT
            --env ACE_VAL_MODE=$E_VAL_MODE
        )
        if [[ "$EXPERT" == "1" ]]; then
            # hi_cascade cascades the trained Hi student through the frozen Lo
            # (path passed with --frozen-lo-checkpoint below).  The segment
            # boundary (sigma=200) is taken from the Hi student's own sigma_min,
            # so ACE_FROZEN_LO_SIGMA_MIN only sets the low end of the Lo segment.
            TEACHER_ENV_FLAGS+=(
                --env ACE_FROZEN_LO_STEPS=2
                --env ACE_FROZEN_LO_SIGMA_MIN=0.005
            )
        fi
        JOB_NAME="${JOB_NAME}-expert${EXPERT}"
    fi
else
    # Default single-model teacher, trained with sigma ~ lognormal(-1.2, 1.8)
    # on [0.002, 150] (the spike config defaults).
    TEACHER_DATASET=01KNM6H3JB1ZNS76HX17AAZRF7:checkpoints
    # This checkpoint predates stored fine coordinates, so name the grid. Keep
    # the path in the command line: the gantry proxy mounts only the Weka
    # folders the command and its config files mention.
    TEACHER_CKPT_FLAG="--teacher-checkpoint /checkpoints/best_histogram_tail.ckpt --teacher-fine-coords /climate-default/2026-02-23-X-SHiELD-AMIP-plus-4K-downscaling/3km.zarr"
    VAL_DATASET=/climate-default/2026-04-29-distillation-teacher-val-dataset/conus_val_2023.zarr
    TEACHER_NUM_STEPS=15
    TEACHER_ENV_FLAGS=()
fi

# Optional override of the student denoising-step count (read by the spike
# config as ACE_STUDENT_STEPS; drives both training and validation sampling).
if [[ -n "$STUDENT_STEPS" ]]; then
    TEACHER_ENV_FLAGS+=(--env ACE_STUDENT_STEPS=$STUDENT_STEPS)
fi

# Optional GAN-stabilizer knobs (fdistill): R1 reg, generator GAN weight, LR
# decay.  Read by fdistill_kl_spike.py as ACE_GAN_R1_REG_WEIGHT /
# ACE_GAN_LOSS_WEIGHT_GEN / ACE_LR_DECAY_STEPS.
if [[ -n "$GAN_R1" ]]; then
    TEACHER_ENV_FLAGS+=(--env ACE_GAN_R1_REG_WEIGHT=$GAN_R1)
fi
if [[ -n "$GAN_WEIGHT" ]]; then
    TEACHER_ENV_FLAGS+=(--env ACE_GAN_LOSS_WEIGHT_GEN=$GAN_WEIGHT)
fi
if [[ -n "$LR_DECAY_STEPS" ]]; then
    TEACHER_ENV_FLAGS+=(--env ACE_LR_DECAY_STEPS=$LR_DECAY_STEPS)
fi

# Optional discriminator tap depth (read by fastgen_train as
# ACE_DISC_FEATURE_DEPTH): offset toward finer resolution from the bottleneck.
if [[ -n "$DISC_FEATURE_DEPTH" ]]; then
    TEACHER_ENV_FLAGS+=(--env ACE_DISC_FEATURE_DEPTH=$DISC_FEATURE_DEPTH)
fi
# Optional resolution-based discriminator taps (read by fastgen_train as
# ACE_DISC_FEATURE_RES), e.g. 32,64; fastgen_train refuses it with an MoE
# teacher or together with ACE_DISC_FEATURE_DEPTH.
if [[ -n "$DISC_FEATURE_RES" ]]; then
    TEACHER_ENV_FLAGS+=(--env "ACE_DISC_FEATURE_RES=$DISC_FEATURE_RES")
fi

# Optional spectral-matching auxiliary loss (fdistill only), read by
# fastgen_train as ACE_SPECTRAL_LOSS_WEIGHT / ACE_SPECTRAL_BAND_GAMMA /
# ACE_SPECTRAL_MIN_WAVENUMBER.  Weight 0/unset leaves the method unchanged.
if [[ -n "$SPECTRAL_WEIGHT" ]]; then
    TEACHER_ENV_FLAGS+=(--env ACE_SPECTRAL_LOSS_WEIGHT=$SPECTRAL_WEIGHT)
fi
if [[ -n "$SPECTRAL_BAND_GAMMA" ]]; then
    TEACHER_ENV_FLAGS+=(--env ACE_SPECTRAL_BAND_GAMMA=$SPECTRAL_BAND_GAMMA)
fi
if [[ -n "$SPECTRAL_MIN_WAVENUMBER" ]]; then
    TEACHER_ENV_FLAGS+=(--env ACE_SPECTRAL_MIN_WAVENUMBER=$SPECTRAL_MIN_WAVENUMBER)
fi

# Optional spectral-aware early stopping (spec-13), read by fastgen_train as
# ACE_EARLY_STOP_PATIENCE / ACE_SPEC_PATIENCE_WINDOW.  Patience 0/unset leaves
# training running to max_iter; the best_student_spec.ckpt selector is active
# regardless.
if [[ -n "$EARLY_STOP_PATIENCE" ]]; then
    TEACHER_ENV_FLAGS+=(--env ACE_EARLY_STOP_PATIENCE=$EARLY_STOP_PATIENCE)
fi
if [[ -n "$SPEC_PATIENCE_WINDOW" ]]; then
    TEACHER_ENV_FLAGS+=(--env ACE_SPEC_PATIENCE_WINDOW=$SPEC_PATIENCE_WINDOW)
fi

# Optional density selector (spec 15): best_student_density.ckpt by lowest
# rolling median of val/density_dev.  The val/density_* metrics are logged regardless.
if [[ "$DENSITY_SELECTOR" == "true" ]]; then
    TEACHER_ENV_FLAGS+=(--env ACE_DENSITY_SELECTOR=1)
fi

# Frozen Lo student for hi_cascade validation (expert 1).  A Weka folder is
# passed on the command line, so the gantry proxy mounts it; a Beaker dataset
# is mounted at /frozen_lo.
EXTRA_DATASET_FLAGS=()
FROZEN_LO_FLAG=()
if [[ -n "$FROZEN_LO_DATASET" ]]; then
    if [[ "$FROZEN_LO_DATASET" == /climate-default/* ]]; then
        FROZEN_LO_FLAG=(--frozen-lo-checkpoint "${FROZEN_LO_DATASET%/}/$FROZEN_LO_PATH")
    elif [[ "$FROZEN_LO_DATASET" == /* ]]; then
        echo "--frozen-lo: a path must be under /climate-default" >&2
        exit 1
    else
        EXTRA_DATASET_FLAGS+=(--dataset $FROZEN_LO_DATASET:/frozen_lo)
        FROZEN_LO_FLAG=(--frozen-lo-checkpoint "/frozen_lo/$FROZEN_LO_PATH")
    fi
fi

gantry run \
    "${DRY_RUN_FLAGS[@]}" \
    --name $JOB_NAME \
    --description "$DESCRIPTION" \
    --priority $PRIORITY \
    --min-runtime $MIN_RUNTIME \
    --cluster ai2/titan \
    --beaker-image $IMAGE \
    "${WANDB_USER_FLAGS[@]}" \
    --env WANDB_JOB_TYPE=distillation \
    "${TEACHER_ENV_FLAGS[@]}" \
    --env-secret WANDB_API_KEY=wandb-api-key-ai2cm-sa \
    --dataset $TEACHER_DATASET:/checkpoints \
    "${EXTRA_DATASET_FLAGS[@]}" \
    --weka climate-default:/climate-default \
    --gpus $NGPU \
    --shared-memory 100GiB \
    --system-python \
    --install "pip install --no-deps ." \
    -- torchrun --nproc-per-node $NGPU -m fme.downscaling.distillation.fastgen_train \
        --config $CONFIG \
        $TEACHER_CKPT_FLAG \
        "${FROZEN_LO_FLAG[@]}" \
        --teacher-num-steps $TEACHER_NUM_STEPS \
        --data-yaml $SCRIPT_PATH/data-config.yaml \
        --val-dataset $VAL_DATASET \
        --val-data-yaml $SCRIPT_PATH/val-data-config.yaml \
        - log_config.name=$JOB_NAME "${FASTGEN_OPTS[@]}"
