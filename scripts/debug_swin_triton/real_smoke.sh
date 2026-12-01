#!/bin/bash
# Throwaway diagnostic: smoke-run the real FM training configs on one GPU each
# (1 rank, the per-GPU batch size of the production runs, wandb off, results in
# /results), to see whether the Triton SCEV abort occurs in the real training
# step and whether DISABLE_LLVM_OPT=disable-lsr avoids it.
#   r1: 1deg Swin as submitted (FME_COMPILE_MODE=default, COMPILE_THREADS=1)
#   r2: r1 plus DISABLE_LLVM_OPT=disable-lsr
#   r3: 4deg Swin (trains fine compiled in production), COMPILE_THREADS=1
D=scripts/debug_swin_triton
RC=configs/experiments/2026-10-19-fm/run_configs
C1=$RC/ace-train-config-1deg-nc-swin-v2.2-v3-fm-e3sm-temperature-c2-cellloss-s0-maskon.yaml
C4=$RC/ace-train-config-4deg-nc-swin-v2.2-v3-fm-e3sm-temperature-c2-cellloss-s0-maskon.yaml
OUT=/results
STOP_AT=${STOP_AT:-"Step 300:"}
export WANDB_MODE=disabled PYTHONFAULTHANDLER=1 TORCHINDUCTOR_COMPILE_THREADS=1

run() {  # name gpu port config batch [ENV=VALUE ...]
  local name=$1 gpu=$2 port=$3 config=$4 batch=$5
  shift 5
  (
    env CUDA_VISIBLE_DEVICES=$gpu TORCHINDUCTOR_CACHE_DIR=/tmp/inductor_$name "$@" \
      timeout 1800 torchrun --nproc_per_node 1 --master_port $port \
      $D/real_train.py $config $OUT/${name}_kernels --override \
      experiment_dir=$OUT/$name train_loader.batch_size=$batch \
      logging.log_to_wandb=false log_train_every_n_batches=20 \
      > $OUT/$name.log 2>&1 &
    pid=$!
    # stop once training has demonstrably progressed
    while kill -0 $pid 2>/dev/null; do
      if grep -q "$STOP_AT" $OUT/$name.log; then
        echo "REACHED '$STOP_AT', stopping" >> $OUT/$name.log
        pkill -TERM -P $pid; kill -TERM $pid
        break
      fi
      sleep 10
    done
    wait $pid
    echo "EXIT $name $?" >> $OUT/$name.log
  ) &
}

run r1 0 29511 $C1 1 FME_COMPILE_MODE=default
run r2 1 29512 $C1 1 FME_COMPILE_MODE=default DISABLE_LLVM_OPT=disable-lsr
run r3 2 29513 $C4 2
wait

for name in r1 r2 r3; do
  echo "=================== $name"
  n=$(ls $OUT/${name}_kernels 2>/dev/null | wc -l)
  echo "kernels saved: $n; last: $(ls $OUT/${name}_kernels 2>/dev/null | tail -1)"
  grep -E "NVIDIA|Starting training step|Step [0-9]+:|Assertion|Fatal Python|make_ptx|make_llir|InductorError|REACHED|EXIT|exitcode|Error" $OUT/$name.log | cut -c1-400 | tail -40
  echo "--- last PRECOMPILE lines"
  grep -E "^PRECOMPILE |\]:PRECOMPILE |PRECOMPILE " $OUT/$name.log | tail -3 | cut -c1-400
  echo "--- kernels with slice_backward + layer_norm_backward"
  ls $OUT/${name}_kernels 2>/dev/null | grep "native_layer_norm_backward" | grep "slice_backward" | head -8
  echo "--- tail"
  tail -25 $OUT/$name.log | cut -c1-300
done
