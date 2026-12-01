"""Throwaway diagnostic for the Triton/LLVM "Value is not SCEVable" abort when
torch.compile'ing the 1deg NoiseConditionedSwinTransformer.

    python repro.py driver --variants full,4deg --parallel 4 --out /results
    python repro.py child --spec '<json>'

The driver runs each variant in its own subprocess (the abort is a SIGABRT),
with inductor compiling in-process (TORCHINDUCTOR_COMPILE_THREADS=1), kernel
sources logged (TORCH_LOGS=kernel_code) and faulthandler on, then prints for
each variant the stages reached and, on failure, the last kernel logged before
the abort and the tail of the log.
"""

import argparse
import concurrent.futures
import copy
import json
import os
import pathlib
import subprocess
import sys
import time

BASE_1DEG = dict(
    embed_dim=320,
    noise_embed_dim=32,
    depth_multiplier=1,
    num_heads=[5, 10, 10, 5],
    window_size=[4, 8],
    patch_size=[2, 2],
    num_levels=3,
    mlp_ratio=4.0,
    drop_path_rate=0.1,
    use_skip=True,
    skip_projection=True,
    mlp_layer="swiglu",
    padding_conf=dict(activate=True, mode="earth", pad_lat=[8, 4], pad_lon=[12, 12]),
)
BASE_4DEG = dict(
    BASE_1DEG,
    embed_dim=256,
    num_heads=[4, 8, 8, 4],
    patch_size=[1, 1],
    num_levels=2,
    padding_conf=dict(activate=True, mode="earth", pad_lat=[2, 1], pad_lon=[3, 3]),
)


def _spec(base=BASE_1DEG, img=(180, 360), **overrides):
    cfg = copy.deepcopy(base)
    extra = {}
    for key in (
        "inductor",
        "env",
        "eval_only",
        "torch_logs",
        "triton_dump",
        "batch",
        "timing_steps",
        "patch_merging",
    ):
        if key in overrides:
            extra[key] = overrides.pop(key)
    cfg.update(overrides)
    return dict(cfg=cfg, img=list(img), **extra)


VARIANTS = {
    # the failing training config
    "full": _spec(torch_logs="kernel_code,aot_graphs", triton_dump=True),
    # control: the 4deg config that trains fine compiled
    "4deg": _spec(BASE_4DEG, (45, 90)),
    # geometry bisection, one change from "full" each
    "embed256": _spec(embed_dim=256, num_heads=[4, 8, 8, 4]),
    "patch1": _spec(
        img=(90, 180),
        patch_size=[1, 1],
        padding_conf=dict(activate=True, mode="earth", pad_lat=[4, 2], pad_lon=[6, 6]),
    ),
    "levels2": _spec(num_levels=2),
    "nodroppath": _spec(drop_path_rate=0.0),
    "nopadconf": _spec(padding_conf=None),
    "mlp": _spec(mlp_layer="mlp"),
    "nocpbscale": _spec(use_cpb_scaling=False),
    "noskipproj": _spec(skip_projection=False),
    # candidate fixes, same model as "full"
    "full_nolsr": _spec(env={"DISABLE_LLVM_OPT": "disable-lsr"}),
    "full_noscale": _spec(env={"TORCHINDUCTOR_DYNAMIC_SCALE_RBLOCK": "0"}),
    "full_eval_nolsr": _spec(eval_only=True, env={"DISABLE_LLVM_OPT": "disable-lsr"}),
    # default inductor compile worker pool (as in the first failed submission)
    "full_pool": _spec(env={"TORCHINDUCTOR_COMPILE_THREADS": None}),
    "full_nolsr_pool": _spec(
        env={"TORCHINDUCTOR_COMPILE_THREADS": None, "DISABLE_LLVM_OPT": "disable-lsr"}
    ),
    # PatchMerging as a reshape/permute space-to-depth instead of four strided
    # slices (monkeypatched here, same function), no env fix
    "full_s2d": _spec(patch_merging="s2d"),
    # 4deg at the effective batch of its training runs (2 per GPU x 2 members)
    "4deg_b4": _spec(BASE_4DEG, (45, 90), batch=4),
    "4deg_b4_nolsr": _spec(
        BASE_4DEG, (45, 90), batch=4, env={"DISABLE_LLVM_OPT": "disable-lsr"}
    ),
    "nodroppath_nolsr": _spec(
        drop_path_rate=0.0, env={"DISABLE_LLVM_OPT": "disable-lsr"}
    ),
    # forward only under no_grad in eval mode (the inference/validation graph)
    "full_eval": _spec(eval_only=True),
}


def _set_inductor_config(settings):
    import torch

    for dotted, value in settings.items():
        obj = torch._inductor.config
        *parents, leaf = dotted.split(".")
        for name in parents:
            obj = getattr(obj, name)
        if not hasattr(obj, leaf):
            raise AttributeError(f"torch._inductor.config has no {dotted}")
        setattr(obj, leaf, value)
        print(f"INDUCTOR_CONFIG {dotted}={value!r}", flush=True)


def _install_hooks(kernel_dir):
    """Save every Triton kernel source before it is compiled, and print every
    autotuner config before it is compiled, so the last ones seen before an
    abort identify the kernel and config that crashed the compiler."""
    from torch._inductor import async_compile
    from torch._inductor.runtime import triton_heuristics

    if kernel_dir is not None:
        kernel_dir = pathlib.Path(kernel_dir)
        kernel_dir.mkdir(parents=True, exist_ok=True)
        counter = [0]
        original_triton = async_compile.AsyncCompile.triton

        def triton(self, kernel_name, source_code, *a, **kw):
            path = kernel_dir / f"{counter[0]:04d}__{kernel_name}.py"
            path.write_text(source_code)
            counter[0] += 1
            return original_triton(self, kernel_name, source_code, *a, **kw)

        async_compile.AsyncCompile.triton = triton

    original_precompile = triton_heuristics.CachingAutotuner._precompile_config

    def _precompile_config(self, cfg):
        name = self.inductor_meta.get("kernel_name", "?")
        print(f"PRECOMPILE {name} {cfg} size_hints={self.size_hints}", flush=True)
        result = original_precompile(self, cfg)
        print(f"PRECOMPILED {name}", flush=True)
        return result

    triton_heuristics.CachingAutotuner._precompile_config = _precompile_config


def kernel(args):
    """Compile one saved inductor Triton kernel source on its own."""
    import torch
    from torch._inductor.codecache import _load_triton_kernel_from_source
    from torch._inductor.runtime.compile_tasks import _set_triton_ptxas_path

    _set_inductor_config(json.loads(args.inductor) if args.inductor else {})
    _install_hooks(None)
    path = pathlib.Path(args.path)
    name = args.name or path.stem.split("__", 1)[1]
    import triton

    print(f"INFO triton={triton.__version__} at {triton.__file__}", flush=True)
    torch.cuda.init()
    props = torch.cuda.get_device_properties(0)
    print(f"INFO gpu={props.name} sm={props.major}.{props.minor} "
          f"sms={props.multi_processor_count}", flush=True)
    _set_triton_ptxas_path()
    autotuner = _load_triton_kernel_from_source(name, path.read_text())
    autotuner.set_compile_info(None, False)
    print(f"STAGE kernel_loaded {name} configs={len(autotuner.configs)}", flush=True)
    autotuner.precompile(warm_cache_only=False)
    print(f"STAGE kernel_precompiled n={len(autotuner.compile_results)}", flush=True)
    print("STAGE done", flush=True)


def _patch_merging_s2d():
    """Replace PatchMerging.forward by an equivalent space-to-depth built from
    reshape/permute, and check it against the strided-slice original."""
    import torch

    from fme.core.models.swin_transformer.swin_layers import PatchMerging

    original = PatchMerging.forward

    def forward(self, x):
        B, H, W, C = x.shape
        # (B, h, i, w, j, C) -> (B, h, w, j, i, C): channel block 2 * j + i,
        # the order of cat([x[0::2, 0::2], x[1::2, 0::2], x[0::2, 1::2],
        # x[1::2, 1::2]]) in the original
        x = x.reshape(B, H // 2, 2, W // 2, 2, C)
        x = x.permute(0, 1, 3, 4, 2, 5).reshape(B, H // 2, W // 2, 4 * C)
        x = self.norm(x)
        x = self.reduction(x)
        return x

    torch.manual_seed(1)
    merge = PatchMerging(6, out_dim=5)
    x = torch.randn(2, 8, 12, 6)
    equal = torch.equal(original(merge, x), forward(merge, x))
    print(f"INFO patch_merging=s2d equal_to_original={equal}", flush=True)
    assert equal
    PatchMerging.forward = forward


def child(args):
    import torch

    spec = json.loads(args.spec)
    torch.set_float32_matmul_precision("high")
    _set_inductor_config(spec.get("inductor", {}))
    _install_hooks(args.kernel_dir)
    if spec.get("patch_merging") == "s2d":
        _patch_merging_s2d()
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        print(f"INFO gpu={props.name} sm={props.major}.{props.minor} "
              f"sms={props.multi_processor_count}", flush=True)

    from fme.ace.registry.swin_transformer import (
        NoiseConditionedSwinTransformerBuilder,
    )
    from fme.core.compile import compile_module
    from fme.core.coordinates import LatLonCoordinates
    from fme.core.dataset_info import DatasetInfo

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_in, n_out, n_labels = 90, 50, 5
    batch = spec.get("batch", 2)
    H, W = spec["img"]
    lat = torch.linspace(-90 + 90 / H, 90 - 90 / H, H, device=device)
    lon = torch.arange(W, device=device) * (360.0 / W)
    info = DatasetInfo(
        horizontal_coordinates=LatLonCoordinates(lat=lat, lon=lon),
        all_labels={f"label{i}" for i in range(n_labels)},
    )
    torch.manual_seed(0)
    module = NoiseConditionedSwinTransformerBuilder(**spec["cfg"]).build(
        n_in, n_out, info
    )
    module = module.to(device)
    n_params = sum(p.numel() for p in module.parameters())
    print(f"INFO device={device} params={n_params} torch={torch.__version__}")
    net = module.conditional_model
    print(
        f"INFO padded_shape={net.padded_shape} token_shape={net.token_shape} "
        f"pad_mult={net.pad_mult}",
        flush=True,
    )
    forward = module if args.no_compile else compile_module(module)
    x = torch.randn(batch, n_in, H, W, device=device)
    labels = torch.nn.functional.one_hot(
        torch.arange(batch, device=device) % n_labels, n_labels
    ).float()

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize()

    if spec.get("eval_only"):
        module.eval()
        with torch.no_grad():
            print("STAGE eval_forward_start", flush=True)
            out = forward(x, labels=labels)
            sync()
            print(f"STAGE eval_forward_ok shape={tuple(out.shape)}", flush=True)
        print("STAGE done", flush=True)
        return

    module.train()
    for step in range(2):
        start = time.time()
        print(f"STAGE step{step}_forward_start", flush=True)
        out = forward(x, labels=labels)
        sync()
        print(
            f"STAGE step{step}_forward_ok shape={tuple(out.shape)} "
            f"t={time.time() - start:.1f}s",
            flush=True,
        )
        loss = out.square().mean()
        start = time.time()
        print(f"STAGE step{step}_backward_start", flush=True)
        loss.backward()
        sync()
        grad_norm = sum(
            float(p.grad.square().sum()) for p in module.parameters() if p.grad is not None
        )
        print(
            f"STAGE step{step}_backward_ok loss={float(loss):.6g} "
            f"grad_sq={grad_norm:.6g} t={time.time() - start:.1f}s",
            flush=True,
        )
        module.zero_grad()
    n_timing = spec.get("timing_steps", args.timing_steps)
    if n_timing:
        times = []
        for _ in range(n_timing + 3):
            sync()
            start = time.time()
            forward(x, labels=labels).square().mean().backward()
            sync()
            times.append(time.time() - start)
            module.zero_grad()
        times = sorted(times[3:])
        peak = torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else 0
        print(
            f"TIMING steps={n_timing} median_ms={1e3 * times[len(times) // 2]:.1f} "
            f"min_ms={1e3 * times[0]:.1f} max_ms={1e3 * times[-1]:.1f} "
            f"peak_mem_gib={peak:.1f}",
            flush=True,
        )
    print("STAGE done", flush=True)


def _run_one(name, spec, out_dir, timeout, timing_steps=0):
    var_dir = out_dir / name
    var_dir.mkdir(parents=True, exist_ok=True)
    log = var_dir / "log.txt"
    env = os.environ.copy()
    env["TORCHINDUCTOR_COMPILE_THREADS"] = "1"
    env["TORCHINDUCTOR_CACHE_DIR"] = f"/tmp/inductor_cache_{name}"
    env["FME_COMPILE_MODE"] = "default"
    env["TORCH_LOGS"] = spec.get("torch_logs", "kernel_code")
    if spec.get("triton_dump"):
        env["TRITON_KERNEL_DUMP"] = "1"
        env["TRITON_DUMP_DIR"] = str(var_dir / "triton_dump")
    for key, value in spec.get("env", {}).items():
        if value is None:
            env.pop(key, None)
        else:
            env[key] = value
    cmd = [
        sys.executable,
        "-X",
        "faulthandler",
        str(pathlib.Path(__file__).resolve()),
        "child",
        "--spec",
        json.dumps(spec),
        "--kernel-dir",
        str(var_dir / "kernels"),
        "--timing-steps",
        str(timing_steps),
    ]
    start = time.time()
    with open(log, "w") as f:
        try:
            returncode = subprocess.run(
                cmd, stdout=f, stderr=subprocess.STDOUT, env=env, timeout=timeout
            ).returncode
        except subprocess.TimeoutExpired:
            returncode = "TIMEOUT"
    return name, returncode, time.time() - start, log


KERNEL_RUNS = {
    "plain": {},
    "llvm_dump": {"LLVM_IR_ENABLE_DUMP": "1"},
    "no_lsr": {"DISABLE_LLVM_OPT": "disable-lsr"},
    "no_scale_rblock": {"TORCHINDUCTOR_DYNAMIC_SCALE_RBLOCK": "0"},
}


def _kernel_followup(name, out_dir, timeout=600):
    """Recompile the last kernel a failed variant saved, standalone."""
    var_dir = out_dir / name
    kernels = sorted((var_dir / "kernels").glob("*.py"))
    if not kernels:
        print(f"KERNEL {name}: no kernels saved")
        return
    last = kernels[-1]
    print(f"KERNEL {name}: last kernel saved before failure: {last.name} "
          f"({len(kernels)} saved)")
    print(f"----- source of {last.name} -----")
    print(last.read_text())
    _kernel_runs(name, last, var_dir, KERNEL_RUNS, timeout)


def _kernel_file(args, out_dir):
    """Compile a saved kernel standalone: as is, without LSR, and with other
    triton versions installed to a side directory."""
    path = pathlib.Path(args.kernel_file).resolve()
    runs = {"plain": {}, "no_lsr": {"DISABLE_LLVM_OPT": "disable-lsr"}}
    for version in filter(None, args.triton_versions.split(",")):
        target = f"/tmp/triton_{version}"
        pip = subprocess.run(
            [sys.executable, "-m", "pip", "install", "--no-deps", "--target", target,
             f"triton=={version}"],
            capture_output=True, text=True,
        )
        print(f"PIP triton=={version} returncode={pip.returncode} "
              f"{pip.stdout.strip().splitlines()[-1:]} {pip.stderr.strip()[-300:]}")
        if pip.returncode == 0:
            runs[f"triton_{version}"] = {"PYTHONPATH": target}
    var_dir = out_dir / "kernel_file"
    var_dir.mkdir(parents=True, exist_ok=True)
    _kernel_runs("kernel_file", path, var_dir, runs, 600)


def _kernel_runs(name, last, var_dir, kernel_runs, timeout):
    for run, extra_env in kernel_runs.items():
        env = os.environ.copy()
        env["TORCHINDUCTOR_COMPILE_THREADS"] = "1"
        env["TORCHINDUCTOR_CACHE_DIR"] = f"/tmp/inductor_cache_{name}_k_{run}"
        env["TRITON_KERNEL_DUMP"] = "1"
        env["TRITON_DUMP_DIR"] = str(var_dir / f"kernel_{run}_triton_dump")
        env.update(extra_env)
        log = var_dir / f"kernel_{run}.log"
        cmd = [sys.executable, "-X", "faulthandler",
               str(pathlib.Path(__file__).resolve()), "kernel", "--path", str(last)]
        with open(log, "w") as f:
            try:
                returncode = subprocess.run(
                    cmd, stdout=f, stderr=subprocess.STDOUT, env=env, timeout=timeout
                ).returncode
            except subprocess.TimeoutExpired:
                returncode = "TIMEOUT"
        lines = log.read_text(errors="replace").splitlines()
        print("-" * 100)
        print(f"KERNEL_RUN {name} {run} env={extra_env} returncode={returncode} "
              f"log_lines={len(lines)}")
        if run == "llvm_dump":
            headers = [line for line in lines if "IR Dump" in line or "Machine code" in line]
            print(f"  {len(headers)} IR dump headers; last 25:")
            for line in headers[-25:]:
                print("  " + line[:300])
            keep = [line for line in lines
                    if line.startswith(("STAGE", "INFO", "PRECOMPILE", "python",
                                        "Fatal", "  File", "Current thread"))
                    or "Assertion" in line]
            for line in keep[-60:]:
                print("  " + line[:400])
        else:
            for line in lines[-60:]:
                print("  " + line[:400])
        sys.stdout.flush()


def _report(name, returncode, seconds, log, spec, tail_lines):
    lines = log.read_text(errors="replace").splitlines()
    stages = [
        line for line in lines if line.startswith(("STAGE", "INFO", "INDUCTOR", "TIMING"))
    ]
    precompiles = [line for line in lines if line.startswith("PRECOMPILE ")]
    if precompiles:
        stages.append("LAST " + precompiles[-1])
    n_kernels = sum("Triton Kernel:" in line for line in lines)
    print("=" * 100)
    print(
        f"VARIANT {name} returncode={returncode} wall={seconds:.0f}s "
        f"kernels_logged={n_kernels} log_lines={len(lines)}"
    )
    print(f"SPEC {json.dumps(spec)}")
    for line in stages:
        print("  " + line)
    ok = returncode == 0 and any(line.startswith("STAGE done") for line in lines)
    print(f"RESULT {name} {'OK' if ok else 'FAIL'}")
    if not ok:
        last = max(
            (i for i, line in enumerate(lines) if "Triton Kernel:" in line),
            default=None,
        )
        if last is not None:
            print(f"----- last kernel logged before failure ({name}) -----")
            for line in lines[last : last + 150]:
                print(line[:400])
        print(f"----- log tail ({name}) -----")
        for line in lines[-tail_lines:]:
            print(line[:400])
    sys.stdout.flush()
    return ok


def driver(args):
    import torch

    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"torch {torch.__version__} cuda {torch.cuda.is_available()}")
    try:
        import triton

        print(f"triton {triton.__version__} at {triton.__file__}")
    except ImportError:
        print("triton not importable")
    if torch.cuda.is_available():
        print(f"gpu {torch.cuda.get_device_name(0)}")
    print(f"cpus {len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count()}")
    if args.kernel_file:
        _kernel_file(args, out_dir)
        return
    names = [name for name in args.variants.split(",") if name]
    specs = {}
    for name in names:
        specs[name] = copy.deepcopy(VARIANTS[name])
    if args.extra:
        for name, spec in json.loads(args.extra).items():
            base = copy.deepcopy(VARIANTS[spec.pop("base", "full")])
            base["cfg"].update(spec.pop("cfg", {}))
            base.update(spec)
            specs[name] = base
    sys.stdout.flush()
    results = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.parallel) as pool:
        futures = [
            pool.submit(_run_one, name, spec, out_dir, args.timeout, args.timing_steps)
            for name, spec in specs.items()
        ]
        for future in concurrent.futures.as_completed(futures):
            name, returncode, seconds, log = future.result()
            results[name] = _report(
                name, returncode, seconds, log, specs[name], args.tail
            )
            if not results[name] and name in args.followup.split(","):
                _kernel_followup(name, out_dir)
    print("=" * 100)
    print("SUMMARY")
    for name in specs:
        print(f"  {name}: {'OK' if results[name] else 'FAIL'}")


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    p_child = sub.add_parser("child")
    p_child.add_argument("--spec", required=True)
    p_child.add_argument("--no-compile", action="store_true")
    p_child.add_argument("--kernel-dir", default=None)
    p_child.add_argument("--timing-steps", type=int, default=0)
    p_kernel = sub.add_parser("kernel")
    p_kernel.add_argument("--path", required=True)
    p_kernel.add_argument("--name", default=None)
    p_kernel.add_argument("--inductor", default="")
    p_driver = sub.add_parser("driver")
    p_driver.add_argument("--variants", default="")
    p_driver.add_argument("--extra", default="", help="JSON {name: spec overrides}")
    p_driver.add_argument("--parallel", type=int, default=4)
    p_driver.add_argument("--timeout", type=int, default=1500)
    p_driver.add_argument("--tail", type=int, default=60)
    p_driver.add_argument("--timing-steps", type=int, default=0)
    p_driver.add_argument("--kernel-file", default="",
                          help="compile this saved kernel standalone instead of variants")
    p_driver.add_argument("--triton-versions", default="",
                          help="also compile --kernel-file with these triton versions")
    p_driver.add_argument("--out", default="/results")
    p_driver.add_argument("--followup", default="full",
                          help="variants whose last kernel is recompiled alone on failure")
    args = parser.parse_args()
    if args.command == "child":
        child(args)
    elif args.command == "kernel":
        kernel(args)
    else:
        driver(args)


if __name__ == "__main__":
    main()
