#!/bin/bash
# torchrun fme.coupled.train with a sidecar that keeps a copy of every "latest" checkpoint the trainer writes
# (checkpoint_every_n_batches), so sub-epoch checkpoints survive. The trainer replaces ckpt.tar atomically, so each
# copy is a complete file; its batch count is the file's own num_batches_seen.   run_with_snapshots.sh <n gpus> <config>
D=/results/training_checkpoints
mkdir -p "$D/snapshots"
(
  last=""
  while :; do
    sig=$(stat -c '%i-%Y-%s' "$D/ckpt.tar" 2>/dev/null || true)
    if [ -n "$sig" ] && [ "$sig" != "$last" ]; then
      cp "$D/ckpt.tar" "$D/snapshots/.copy.tmp" && mv "$D/snapshots/.copy.tmp" "$D/snapshots/ckpt_$(date -u +%Y%m%dT%H%M%S).tar" && last=$sig
    fi
    sleep 15
  done
) &
SIDE=$!
torchrun --nproc_per_node="$1" -m fme.coupled.train "$2"
rc=$?
sleep 40
kill "$SIDE" 2>/dev/null
exit $rc
