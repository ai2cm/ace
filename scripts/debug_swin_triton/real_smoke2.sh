#!/bin/bash
# Throwaway diagnostic, second round (see real_smoke.sh):
#   k*: the reduction kernel that aborts in the real 1deg run (C=320, 9216
#       rows) and its counterpart that compiles in the real 4deg run (C=256,
#       18432 rows), each also with the other's row count, compiled standalone
#   r4: real 1deg Swin, no env fix, PatchMerging monkeypatched to an equivalent
#       reshape/permute space-to-depth
#   r5: real 1deg Swin with DISABLE_LLVM_OPT=disable-lsr and the default
#       inductor compile worker pool (no TORCHINDUCTOR_COMPILE_THREADS)
D=scripts/debug_swin_triton
RC=configs/experiments/2026-10-19-fm/run_configs
C1=$RC/ace-train-config-1deg-nc-swin-v2.2-v3-fm-e3sm-temperature-c2-cellloss-s0-maskon.yaml
OUT=/results
STOP_AT=${STOP_AT:-"Step 100:"}
export WANDB_MODE=disabled PYTHONFAULTHANDLER=1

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

run r4 0 29511 $C1 1 FME_COMPILE_MODE=default TORCHINDUCTOR_COMPILE_THREADS=1 DEBUG_PATCH_MERGING=s2d
run r5 1 29512 $C1 1 FME_COMPILE_MODE=default DISABLE_LLVM_OPT=disable-lsr

# standalone kernels while the runs load their data (GPU 0 is idle until then)
for k in real1deg_c320_x9216 edit_c320_x18432 real4deg_c256_x18432 edit_c256_x9216; do
  echo "########## KERNEL $k"
  CUDA_VISIBLE_DEVICES=0 python $D/repro.py driver --kernel-file $D/${k}__*.py --out $OUT/k_$k \
    | grep -E "KERNEL_RUN|Assertion|STAGE done|LAST|PRECOMPILE .*(XBLOCK: 64, R0_BLOCK: 64)" | cut -c1-330
done
wait

for name in r4 r5; do
  echo "=================== $name"
  n=$(ls $OUT/${name}_kernels 2>/dev/null | wc -l)
  echo "kernels saved: $n; last: $(ls $OUT/${name}_kernels 2>/dev/null | tail -1)"
  grep -E "patch_merging|Starting training step|Step [0-9]+:|Assertion|Fatal Python|make_ptx|InductorError|subprocess exited|REACHED|EXIT|exitcode" $OUT/$name.log | cut -c1-400 | tail -30
  echo "--- last PRECOMPILE lines"
  grep "PRECOMPILE " $OUT/$name.log | tail -2 | cut -c1-400
  echo "--- kernels with slice_backward"
  ls $OUT/${name}_kernels 2>/dev/null | grep -c "slice_backward"
done
