"""Throwaway diagnostic: run fme.ace.train on a real training config with the
kernel/config hooks of repro.py installed, so an abort in the Triton compiler
names the kernel and autotuner config being compiled.

    torchrun --nproc_per_node 1 real_train.py CONFIG KERNEL_DIR [--override ...]
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import os  # noqa: E402

from repro import _install_hooks, _patch_merging_s2d  # noqa: E402

if __name__ == "__main__":
    config, kernel_dir = sys.argv[1], sys.argv[2]
    overrides = sys.argv[3:]
    if overrides and overrides[0] == "--override":
        overrides = overrides[1:]
    _install_hooks(kernel_dir)
    if os.environ.get("DEBUG_PATCH_MERGING") == "s2d":
        _patch_merging_s2d()

    from fme.ace.train.train import main
    from fme.core.distributed.distributed import Distributed

    with Distributed.context():
        main(config, override_dotlist=overrides)
