"""
Operator-level energy benchmark: time, energy and kernels of EVERY operation of every model,
plus controlled experiments that change one parameter at a time.

Why: the whole-model numbers say WHICH model is efficient. This script says WHY, down to one line
of model code: for every operation it records
    timm source line -> PyTorch call -> aten op (+ shapes, stride, groups ...) -> GPU kernel(s)
and measures, for that operation alone on the H100:
    time per call, energy per call (NVML energy counter), power, SM clock,
    FLOPs (PyTorch FlopCounterMode), ideal bytes (inputs read once + outputs written once).
`--ncu` adds hardware counters per operation (DRAM bytes, L2 hit rate, SM / DRAM / tensor-core / FMA busy).

Part A, model operations: one forward pass of each model is recorded op by op (TorchDispatchMode).
  Identical ops (same op, same shapes, e.g. the 5 identical blocks of ResNet stage 3) are measured once
  and counted 5 times. Sum over ops of count x energy = energy of one forward pass, compared with the
  energy measured for the whole model in bench_*/bench.csv (closure check).
Part B, experiments: one parameter changed at a time, the rest fixed (conv groups 1 -> depthwise,
  kernel size, channel width, memory layout, attention implementation, batch size with cold / warm
  cache, operator fusion).

How one operation is measured:
  - fresh random inputs with the exact shape / strides / dtype of the model (index tensors keep their
    real values); enough copies of the inputs that they do not fit in the 50 MB L2 cache ("cold"),
    like weights and activations in a real batch-256 forward pass. Experiments marked "hot" reuse one
    copy, so small inputs stay in L2.
  - cuDNN picks its algorithm in 3 warm-up calls (cudnn.benchmark, like the other scripts)
  - R calls captured in one CUDA graph (no launch gaps), R chosen so one replay takes ~5 ms
  - energy: graph replayed for MEASURE_S seconds; start and end are aligned to updates of the NVML
    energy counter, so the energy is exact to a few ms out of 2 s
  - kernels: torch.profiler on one extra call: kernel names, their times, and the aten call chain
    that launched them (e.g. aten::conv2d > aten::convolution > aten::_convolution > aten::cudnn_convolution)

Output: helma_bench/results/v2.2_results/opbench_<jobid>/
  ops.csv          one row per distinct op per model: where in the code, shapes, kernels, us, J, W, TFLOP/s ...
  experiments.csv  one row per experiment case
  kernels.csv      one row per kernel of every op / case, with the aten call chain
  closure.csv      per model: sum over ops vs the whole-model measurement in bench_*/bench.csv
  run_info.json    GPU, idle power, settings
  with --ncu:  ncu_ops.csv (counters per op / case), ncu_kernels.csv (per kernel), reports/

Run:   python opbench_vision.py                                  (all models at batch 256 + experiments, ~45 min)
       python opbench_vision.py --ncu --out <same folder>        (hardware counters for the same ops, ~1 h)
       python opbench_vision.py --quick --models resnet50.a1_in1k --skip-experiments   (2-minute check)
"""
import argparse
import glob
import json
import math
import os
import subprocess
import sys
import time
import traceback

import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves, tree_map

from profile_vision import MODELS, RoleHooks, kernel_kind, load_model, short_kernel_name

# =============================================================================
# 1. Settings
# =============================================================================
MODELS = MODELS[:-1]      # ViT-B IN-21k is the same network as ViT-B IN-1k: same ops
BATCH = 256
WARM_S = 0.5              # seconds of replay before measuring (power and clock settle)
MEASURE_S = 2.0           # seconds of replay per measurement
REPLAY_S = 0.005          # one CUDA-graph replay lasts about this long (R calls of the op)
MAX_R = 2000              # at most this many calls in one graph
COLD_BYTES = 160e6        # input copies cycled until they exceed ~3x the 50 MB L2 cache
MAX_COPIES = 64
HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.normpath(os.path.join(HERE, "..", "results", "v2.2_results"))
DEV = "cuda" if torch.cuda.is_available() else "cpu"     # cpu only for a code test without GPU

torch.backends.cuda.matmul.allow_tf32 = True       # FP32 weights, TF32 math (same as the other scripts)
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True


# =============================================================================
# 2. GPU power and energy (NVML)
# =============================================================================
class Power:
    """NVML energy counter, power, SM clock and power-cap flag of the GPU PyTorch uses."""

    def __init__(self):
        self.h = None
        try:
            import pynvml
            pynvml.nvmlInit()
            uuid = "GPU-" + str(torch.cuda.get_device_properties(0).uuid).replace("GPU-", "")
            self.h, self.nv = pynvml.nvmlDeviceGetHandleByUUID(uuid), pynvml
        except Exception as e:
            if DEV == "cuda":
                sys.exit(f"FAILED: cannot read the GPU energy counter (NVML): {e}")
            print(f"  NVML not available ({e}): CPU code test, no energy numbers", flush=True)

    def energy_mJ(self):
        return self.nv.nvmlDeviceGetTotalEnergyConsumption(self.h) if self.h else 0

    def sample(self):
        if not self.h:
            return {}
        reasons = self.nv.nvmlDeviceGetCurrentClocksEventReasons(self.h)
        return {"power_W": self.nv.nvmlDeviceGetPowerUsage(self.h) / 1000,
                "sm_MHz": self.nv.nvmlDeviceGetClockInfo(self.h, self.nv.NVML_CLOCK_SM),
                "capped": bool(reasons & self.nv.nvmlClocksEventReasonSwPowerCap)}

    def idle_W(self, seconds=5):
        if not self.h:
            return float("nan")
        e0, t0 = self.energy_mJ(), time.perf_counter()
        time.sleep(seconds)
        return (self.energy_mJ() - e0) / 1000 / (time.perf_counter() - t0)


def sync():
    if DEV == "cuda":
        torch.cuda.synchronize()


# =============================================================================
# 3. Measuring one operation
# =============================================================================
def nbytes(obj):
    """Bytes of all tensors in obj (a broadcast tensor counts its real storage only)."""
    return sum(min(t.numel() * t.element_size(), t.untyped_storage().nbytes())
               for t in tree_leaves(obj) if isinstance(t, torch.Tensor))


def library(kernel, chain=""):
    """Which library ran this kernel: decided by the PyTorch call that launched it, then by the kernel name."""
    n, c = kernel.lower(), chain.lower()
    if n.startswith(("memcpy", "memset")):
        return "driver copy (no kernel)"
    if "efficient_attention" in c or "flash_attention" in c or "fmha" in n:
        return "PyTorch attention (CUTLASS)"
    if "cudnn" in c or "cudnn" in n:
        return "cuDNN"
    if any(p in n for p in ("gemm", "nvjet", "cublas", "xmma", "cutlass")):
        return "cuBLAS"
    if "triton" in n:
        return "Triton"
    return "PyTorch native"


def kernels_of(fn):
    """Kernels launched by one call of fn, with the aten call chain that launched each one."""
    if DEV != "cuda":
        return []
    from torch.profiler import ProfilerActivity, profile
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        fn()
        sync()
    rows = []
    for evt in prof.events():
        for k in getattr(evt, "kernels", None) or []:
            chain, e = [], evt
            while e is not None:
                chain.append(e.name)
                e = e.cpu_parent
            ch = " > ".join(reversed(chain))
            rows.append({"kernel": short_kernel_name(k.name), "kernel_full": k.name, "kind": kernel_kind(k.name),
                         "library": library(k.name, ch), "us": k.duration, "chain": ch})
    if not rows:     # older/newer profiler without evt.kernels: names and times only
        for evt in prof.events():
            if str(getattr(evt, "device_type", "")).endswith("CUDA"):
                rows.append({"kernel": short_kernel_name(evt.name), "kernel_full": evt.name, "kind": kernel_kind(evt.name),
                             "library": library(evt.name), "us": getattr(evt, "device_time", float("nan")), "chain": ""})
    return rows


def count_flops(fn):
    from torch.utils.flop_counter import FlopCounterMode
    with FlopCounterMode(display=False) as fc:
        fn()
    return fc.get_total_flops()


def replay_step(fns, R):
    """One 'step' = R calls of the op, cycling through the input copies. CUDA graph if possible."""
    def eager():
        for i in range(R):
            fns[i % len(fns)]()
    if DEV != "cuda":
        return eager, False
    try:
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):                 # warm-up on a side stream (required before capture)
            for f in fns:
                f()
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            eager()
        g.replay()
        sync()
        return g.replay, True
    except Exception as e:
        print(f"    (no CUDA graph: {type(e).__name__}: {str(e)[:120]}) -> eager loop", flush=True)
        sync()
        return eager, False


def time_and_energy(step, R, power, measure_s):
    """us per call (CUDA events), and J per call from the NVML energy counter over measure_s seconds."""
    def run():
        step()
        sync()
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < WARM_S:
        run()
    # precise time: CUDA events around enough replays for ~0.3 s
    t1 = time.perf_counter()
    run()
    one = time.perf_counter() - t1
    n_ev = max(3, min(200, int(0.3 / max(one, 1e-6))))
    if DEV == "cuda":
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(n_ev):
            step()
        b.record()
        sync()
        us = a.elapsed_time(b) * 1000 / (n_ev * R)
    else:
        t1 = time.perf_counter()
        for _ in range(n_ev):
            run()
        us = (time.perf_counter() - t1) * 1e6 / (n_ev * R)
    res = {"us_call": us}
    if not power.h:
        return res

    def until_counter_moves():           # keep the GPU busy until the energy counter updates
        e0, n, t = power.energy_mJ(), 0, time.perf_counter()
        while True:
            run()
            n += 1
            e = power.energy_mJ()
            if e != e0 or time.perf_counter() - t > 2:
                return e, time.perf_counter(), n
    e_start, t_start, _ = until_counter_moves()
    n, samples, t_next = 0, [], t_start
    while time.perf_counter() - t_start < measure_s:
        run()
        n += 1
        if time.perf_counter() >= t_next:
            samples.append(power.sample())
            t_next += 0.2
    e_end, t_end, extra = until_counter_moves()
    n += extra
    joules, secs = (e_end - e_start) / 1000, t_end - t_start
    s = pd.DataFrame(samples)
    res.update({"J_call": joules / (n * R), "power_W": joules / secs, "s_measured": secs,
                "sm_MHz": s.sm_MHz.mean() if len(s) else float("nan"),
                "power_capped_frac": s.capped.mean() if len(s) else float("nan")})
    return res


def measure(case, power, idle_W, measure_s):
    """Everything about one case (one model op or one experiment setting)."""
    row = {k: v for k, v in case.items() if k not in ("build",)}
    try:
        with torch.inference_mode():
            f0 = case["build"]()
            for _ in range(3):                      # cuDNN algorithm search happens here
                out = f0()
            sync()
            row["out_MB"] = nbytes(out) / 1e6
            del out
            row["ideal_MB"] = (case["in_bytes"] + row["out_MB"] * 1e6) / 1e6
            try:
                row["gflops"] = count_flops(f0) / 1e9
            except Exception as e:
                row["gflops"], row["note_flops"] = float("nan"), f"FLOPs not counted: {type(e).__name__}"
            try:
                kern = kernels_of(f0)
            except Exception as e:
                kern, row["note_kernels"] = [], f"kernel list failed: {type(e).__name__}: {str(e)[:100]}"
            t1 = time.perf_counter()
            for _ in range(3):
                f0()
            sync()
            t_call = (time.perf_counter() - t1) / 3
            copies = 1 if case.get("hot") else int(min(MAX_COPIES, max(1, math.ceil(COLD_BYTES / max(case["in_bytes"], 1)))))
            R = int(min(MAX_R, max(1, round(REPLAY_S / max(t_call, 1e-7)))))
            copies = min(copies, R)
            fns = [f0] + [case["build"]() for _ in range(copies - 1)]
            step, graphed = replay_step(fns, R)
            row.update({"calls_per_replay": R, "input_copies": copies, "cuda_graph": graphed})
            row.update(time_and_energy(step, R, power, measure_s))
            del step, fns, f0
    except Exception as e:
        row["error"] = f"{type(e).__name__}: {str(e)[:300]}"
        print(f"    ERROR {row['id']}: {row['error']}", flush=True)
        kern = []
    finally:
        sync()
        if DEV == "cuda":
            torch.cuda.empty_cache()
    if "us_call" in row:
        s = row["us_call"] * 1e-6
        row["TFLOPs"] = row["gflops"] * 1e9 / s / 1e12
        row["GBps_ideal"] = row["ideal_MB"] * 1e6 / s / 1e9
        row["flop_per_byte_ideal"] = row["gflops"] * 1e9 / max(row["ideal_MB"] * 1e6, 1)
    if "J_call" in row:
        row["dyn_J_call"] = row["J_call"] - idle_W * row["us_call"] * 1e-6     # energy above idle
        row["pJ_per_flop"] = row["J_call"] / (row["gflops"] * 1e9) * 1e12 if row["gflops"] > 0 else float("nan")
        row["pJ_per_byte_ideal"] = row["J_call"] / (row["ideal_MB"] * 1e6) * 1e12
    row["kernels"] = " | ".join(k["kernel"] for k in kern)
    row["n_kernels"] = len(kern)
    row["libraries"] = " | ".join(dict.fromkeys(k["library"] for k in kern))
    row["kinds"] = " | ".join(dict.fromkeys(k["kind"] for k in kern))
    main = max(kern, key=lambda k: k["us"] or 0) if kern else None
    row["main_kernel_kind"] = main["kind"] if main else ""
    for k in kern:
        k["id"] = case["id"]
    return row, kern


# =============================================================================
# 4. Part A: every operation of a model
# =============================================================================
class Spec:
    """Shape, strides and dtype of a tensor argument (integer / bool tensors keep their values)."""

    def __init__(self, t):
        self.shape, self.stride, self.dtype = tuple(t.shape), tuple(t.stride()), t.dtype
        self.extent = 0 if t.numel() == 0 else 1 + sum((s - 1) * st for s, st in zip(t.shape, t.stride()))
        keep = not (t.is_floating_point() or t.is_complex()) and t.numel() <= 10_000_000
        self.values = t.detach().cpu().clone() if keep else None

    def key(self):
        return (self.shape, self.stride, str(self.dtype))

    def nbytes(self):
        return self.extent * torch.empty((), dtype=self.dtype).element_size()

    def make(self):
        if self.values is not None:
            return self.values.to(DEV)
        if self.dtype.is_floating_point:
            base = torch.randn(self.extent, dtype=self.dtype, device=DEV)
        else:
            base = torch.zeros(self.extent, dtype=self.dtype, device=DEV)
        return base.as_strided(self.shape, self.stride)


def code_location():
    """Deepest timm line and deepest torch.nn line on the Python stack: where this op is written."""
    frames = traceback.extract_stack()
    def fmt(f, root):
        rel = f.filename.split(root, 1)[-1]
        return f"{root}{rel}:{f.lineno} {f.name}(): {(f.line or '').strip()}"
    timm_f = [f for f in frames if "/timm/" in f.filename]
    nn_f = [f for f in frames if "/torch/nn/" in f.filename]
    return (fmt(timm_f[-1], "timm/") if timm_f else "", fmt(nn_f[-1], "torch/nn/") if nn_f else "")


class OpRecorder(TorchDispatchMode):
    """Records every op of one forward pass: function, argument specs, layer, code line."""

    def __init__(self):
        super().__init__()
        self.ops, self.stack = [], []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        out = func(*args, **kwargs)
        name = str(func)
        if func.is_view or name.split(".")[1].startswith(("empty", "new_empty", "detach", "alias", "lift")):
            return out
        ins = {t.data_ptr() for t in tree_leaves((args, kwargs)) if isinstance(t, torch.Tensor)}
        outs = [t for t in tree_leaves(out) if isinstance(t, torch.Tensor)]
        inplace = name.split(".")[1].endswith("_")
        if not inplace and outs and all(t.data_ptr() in ins for t in outs):
            return out                       # returned (a view of) its input: no work (e.g. dropout in eval)
        spec = tree_map(lambda t: Spec(t) if isinstance(t, torch.Tensor) else t, (args, kwargs))
        timm_line, torch_line = code_location()
        fqn, role = self.stack[-1] if self.stack else ("", "other")
        self.ops.append({"func": func, "spec": spec, "module": fqn, "role": role,
                         "code_timm": timm_line, "code_torch": torch_line})
        return out


def describe(func, spec):
    """Short human-readable shapes and the parameters that matter for this op."""
    args, kwargs = spec
    shapes = [s.shape for s in tree_leaves((args, kwargs)) if isinstance(s, Spec)]
    name = str(func).split(".")[1]
    p = {}
    if name in ("conv2d", "convolution", "_convolution") and len(shapes) >= 2:
        x, w = shapes[0], shapes[1]
        rest = list(args[3:]) + [kwargs.get(k) for k in ("stride", "padding", "dilation", "groups") if k in kwargs]
        groups = rest[3] if name == "conv2d" and len(rest) > 3 else (args[8] if name != "conv2d" and len(args) > 8 else 1)
        p = {"N": x[0], "C_in": x[1], "H": x[2], "W": x[3], "C_out": w[0], "k": f"{w[2]}x{w[3]}",
             "stride": rest[0] if rest else 1, "groups": groups,
             "conv_type": "depthwise" if groups == x[1] and groups > 1 else ("1x1" if w[2] == w[3] == 1 else f"{w[2]}x{w[3]}")}
    elif name in ("linear", "addmm", "mm", "matmul", "bmm") and len(shapes) >= 2:
        a, b = shapes[0], shapes[1]
        rows = math.prod(a[:-1])
        p = {"M_rows": rows, "K": a[-1], "N_out": b[0] if name == "linear" else b[-1]}
    elif "attention" in name and len(shapes) >= 3:
        q = shapes[0]
        p = {"batch": q[0], "heads": q[1], "tokens": q[2], "head_dim": q[3]}
    return " ; ".join(str(s) for s in shapes), p


def model_cases(model_name, batch):
    """One case per distinct op of the model (same op + same input specs = same case)."""
    model, img = load_model(model_name, device=DEV, pretrained=False)
    x = torch.randn(batch, 3, img, img, device=DEV)
    rec = OpRecorder()
    with torch.inference_mode(), RoleHooks(model, lambda role, fqn: rec.stack.append((fqn, role)),
                                           lambda: rec.stack.pop()), rec:
        model(x)
    del model, x
    if DEV == "cuda":
        torch.cuda.empty_cache()
    short = model_name.split(".")[0]
    groups = {}
    for op in rec.ops:
        key = (str(op["func"]), repr(tree_map(lambda s: s.key() if isinstance(s, Spec) else s, op["spec"])))
        g = groups.setdefault(key, {"first": op, "count": 0, "modules": [], "roles": [], "code": []})
        g["count"] += 1
        g["modules"].append(op["module"])
        g["roles"].append(op["role"])
        g["code"].append(op["code_timm"])
    cases = []
    for i, g in enumerate(groups.values()):
        op = g["first"]
        shapes, params = describe(op["func"], op["spec"])

        def build(func=op["func"], spec=op["spec"]):
            args, kwargs = tree_map(lambda s: s.make() if isinstance(s, Spec) else s, spec)
            return lambda: func(*args, **kwargs)
        cases.append({
            "id": f"{short}/op{i:03d}", "model": model_name, "batch": batch, "img": img,
            "aten_op": str(op["func"]), "count_per_forward": g["count"],
            "role": ";".join(dict.fromkeys(g["roles"])),
            "modules": " ".join(dict.fromkeys(m for m in g["modules"] if m))[:300],
            "code_timm": " || ".join(dict.fromkeys(c for c in g["code"] if c))[:400],
            "code_torch": op["code_torch"], "shapes": shapes, **params,
            "in_bytes": sum(s.nbytes() for s in tree_leaves(op["spec"]) if isinstance(s, Spec)),
            "images_per_call": batch, "build": build,
        })
    return cases


# =============================================================================
# 5. Part B: experiments, one parameter changed at a time
# =============================================================================
def rand(*shape, cl=False):
    t = torch.randn(*shape, device=DEV)
    return t.to(memory_format=torch.channels_last) if cl else t


def exp_case(experiment, name, build, in_bytes, images, note="", hot=False, **params):
    return {"id": f"{experiment}/{name}", "experiment": experiment, "case": name, "note": note, "hot": hot,
            "in_bytes": in_bytes, "images_per_call": images, "build": build, **params}


def conv_case(experiment, name, N, c_in, c_out, hw, k, groups=1, layout="NCHW", note="", **extra):
    cl = layout == "NHWC"

    def build():
        x = rand(N, c_in, hw, hw, cl=cl)
        conv = nn.Conv2d(c_in, c_out, k, 1, k // 2, groups=groups, bias=False).to(DEV).eval()
        if cl:
            conv = conv.to(memory_format=torch.channels_last)
        return lambda: conv(x)
    w_bytes = c_out * (c_in // groups) * k * k * 4
    return exp_case(experiment, name, build, N * c_in * hw * hw * 4 + w_bytes, N, note,
                    N=N, C_in=c_in, C_out=c_out, H=hw, k=f"{k}x{k}", groups=groups, layout=layout,
                    inputs_per_output=(c_in // groups) * k * k, **extra)


def linear_case(experiment, name, rows, d_in, d_out, images, note="", hot=False):
    def build():
        x = rand(rows, d_in)
        lin = nn.Linear(d_in, d_out).to(DEV).eval()
        return lambda: lin(x)
    return exp_case(experiment, name, build, (rows * d_in + d_in * d_out + d_out) * 4, images, note, hot=hot,
                    M_rows=rows, K=d_in, N_out=d_out)


def sdpa_backend(name):
    from torch.nn.attention import SDPBackend, sdpa_kernel
    return sdpa_kernel(getattr(SDPBackend, name))


def vit_attention_case(experiment, name, b, heads, impl, note=""):
    n, d = 197, 64

    def build():
        q, k, v = rand(b, heads, n, d), rand(b, heads, n, d), rand(b, heads, n, d)
        if impl == "sdpa_default":
            return lambda: F.scaled_dot_product_attention(q, k, v)

        if impl == "sdpa_math":
            def f():
                with sdpa_backend("MATH"):
                    return F.scaled_dot_product_attention(q, k, v)
            return f

        def manual():                         # what attention does, written out (timm's non-fused path)
            a = (q * d ** -0.5) @ k.transpose(-2, -1)
            return a.softmax(-1) @ v
        return manual
    return exp_case(experiment, name, build, 3 * b * heads * n * d * 4, b, note,
                    batch=b, heads=heads, tokens=n, head_dim=d, impl=impl)


def swin_attention_case(experiment, name, b, windows, heads, shifted, impl, note=""):
    """Swin window attention at one stage, written like timm's WindowAttention (both code paths)."""
    n, d = 49, 32
    bw = b * windows

    def build():
        q, k, v = rand(bw, heads, n, d), rand(bw, heads, n, d), rand(bw, heads, n, d)
        bias = rand(1, heads, n, n)                 # relative position bias
        mask = rand(windows, n, n) if shifted else None   # shift mask
        if impl == "manual":                        # timm default: separate kernels
            def f():
                a = (q * d ** -0.5) @ k.transpose(-2, -1)
                a = a + bias
                if mask is not None:
                    a = a.view(-1, windows, heads, n, n) + mask.unsqueeze(1).unsqueeze(0)
                    a = a.view(-1, heads, n, n)
                return a.softmax(-1) @ v
            return f

        def fused():                                # timm fused path (TIMM_FUSED_ATTN=2)
            m = bias
            if mask is not None:
                m = m + mask.view(1, windows, 1, n, n).expand(b, -1, heads, -1, -1).reshape(-1, heads, n, n)
            return F.scaled_dot_product_attention(q, k, v, attn_mask=m)
        return fused
    return exp_case(experiment, name, build, 3 * bw * heads * n * d * 4, b, note,
                    batch=b, windows_per_image=windows, heads=heads, tokens=n, head_dim=d, shifted=shifted, impl=impl)


def unary_case(experiment, name, shape, fn, images, note="", hot=False, second=None):
    def build():
        x = rand(*shape)
        y = rand(*second) if second else None
        return (lambda: fn(x, y)) if second else (lambda: fn(x))
    n_in = math.prod(shape) + (math.prod(second) if second else 0)
    return exp_case(experiment, name, build, n_in * 4, images, note, hot=hot, shape=str(tuple(shape)))


def experiment_cases(batch=BATCH, quick=False):
    B = batch
    cases = []
    # E1 regular -> grouped -> depthwise 3x3 conv: the only change is `groups`
    for g in [1, 2, 4, 8, 16, 32, 64, 128, 256]:
        cases.append(conv_case("E1_conv_groups", f"groups{g}", B, 256, 256, 24, 3, groups=g,
                               note="nn.Conv2d(256, 256, 3, padding=1, groups=g); g=256 is depthwise"))
    # E2 filter size, regular vs depthwise: 9 vs 25 vs 49 inputs per output (times channels for regular)
    for k in [3, 5, 7]:
        cases.append(conv_case("E2_kernel_size", f"regular_{k}x{k}", B, 256, 256, 24, k))
        cases.append(conv_case("E2_kernel_size", f"depthwise_{k}x{k}", B, 256, 256, 24, k, groups=256))
    # E3 1x1 conv width: same pixels, channels 32 ... 2048 (work per byte grows with width)
    for c in [32, 64, 128, 256, 512, 1024, 2048]:
        cases.append(conv_case("E3_pointwise_width", f"c{c}", B, c, c, 18, 1))
    # E4 memory layout: PyTorch default NCHW vs channels_last (NHWC) for the same convs
    for lay in ["NCHW", "NHWC"]:
        cases.append(conv_case("E4_layout", f"resnet_conv2_3x3_{lay}", B, 256, 256, 18, 3, layout=lay,
                               note="ResNet layer3 conv2"))
        cases.append(conv_case("E4_layout", f"resnet_conv1_1x1_{lay}", B, 1024, 256, 18, 1, layout=lay,
                               note="ResNet layer3 conv1"))
        cases.append(conv_case("E4_layout", f"effnet_depthwise_3x3_{lay}", B, 768, 768, 24, 3, groups=768,
                               layout=lay, note="EfficientNetV2-S blocks.4 depthwise"))
    # E5 Linear (GEMM) width: ViT tokens, d -> 4d (ViT-S d=384, ViT-B d=768)
    for d in [96, 192, 384, 768, 1024]:
        cases.append(linear_case("E5_linear_width", f"d{d}", B * 197, d, 4 * d, B, note="MLP fc1: d -> 4d"))
    # E6 attention implementations
    for heads, tag in [(6, "vitS"), (12, "vitB")]:
        for impl in ["sdpa_default", "sdpa_math", "manual"]:
            cases.append(vit_attention_case("E6_attention", f"{tag}_{impl}", B, heads, impl))
    for stage, windows, heads in [("s1", 64, 3), ("s3", 4, 12)]:
        for shifted in [False, True]:
            for impl in ["manual", "fused"]:
                cases.append(swin_attention_case("E6_attention", f"swin_{stage}_{'shift' if shifted else 'noshift'}_{impl}",
                                                 B, windows, heads, shifted, impl))
    # E7 batch size: GEMM (weights reused) vs attention (no weights) vs GELU (no reuse), cold vs warm cache
    for b in [b for b in [1, 2, 4, 8, 16, 32, 64, 128, 256] if b <= B]:
        cases.append(linear_case("E7_batch", f"vitB_fc1_b{b}", b * 197, 768, 3072, b))
        cases.append(vit_attention_case("E7_batch", f"vitB_attention_b{b}", b, 12, "sdpa_default"))
        for hot in [False, True]:
            cases.append(unary_case("E7_batch", f"vitB_gelu_b{b}_{'warm' if hot else 'cold'}", (b, 197, 3072),
                                    F.gelu, b, hot=hot, note="warm = same input every call (stays in L2 if it fits)"))
    # E8 memory-bound ops on the same tensors
    big = (B, 256, 72, 72)                                     # ResNet layer1 output
    bn = nn.BatchNorm2d(256).to(DEV).eval()
    cases += [
        unary_case("E8_memory_ops", "batchnorm_eval", big, lambda x: bn(x), B),
        unary_case("E8_memory_ops", "relu", big, F.relu, B),
        unary_case("E8_memory_ops", "relu_inplace", big, F.relu_, B),
        unary_case("E8_memory_ops", "silu", big, F.silu, B),
        unary_case("E8_memory_ops", "gelu", big, F.gelu, B),
        unary_case("E8_memory_ops", "add_residual", big, lambda x, y: x + y, B, second=big),
        unary_case("E8_memory_ops", "copy_nchw_to_nhwc", big, lambda x: x.contiguous(memory_format=torch.channels_last), B),
        unary_case("E8_memory_ops", "layernorm_vitB", (B, 197, 768), lambda x: F.layer_norm(x, (768,)), B),
        unary_case("E8_memory_ops", "se_squeeze_mean", (B, 768, 24, 24), lambda x: x.mean((2, 3), keepdim=True), B),
        unary_case("E8_memory_ops", "se_excite_mul", (B, 768, 24, 24), lambda x, s: x * s, B, second=(B, 768, 1, 1)),
    ]
    # E9 fusion: conv -> BatchNorm -> ReLU as 3 ops vs BN folded into the conv weights
    def fusion(kind):
        def build():
            x = rand(B, 256, 18, 18)
            conv = nn.Conv2d(256, 256, 3, 1, 1, bias=False).to(DEV).eval()
            bnf = nn.BatchNorm2d(256).to(DEV).eval()
            bnf.running_var.uniform_(0.5, 2)
            if kind == "separate":
                return lambda: F.relu(bnf(conv(x)))
            s = bnf.weight / torch.sqrt(bnf.running_var + bnf.eps)      # bn_folded: BN merged into the conv
            w = conv.weight * s.view(-1, 1, 1, 1)
            b = bnf.bias - bnf.running_mean * s
            return lambda: F.relu(F.conv2d(x, w, b, padding=1))
        return build
    for kind in ["separate", "bn_folded"]:      # torch.compile left out: the container's Triton cannot find libcuda.so
        cases.append(exp_case("E9_fusion", kind, fusion(kind), (B * 256 * 18 * 18 + 256 * 256 * 9) * 4, B,
                              note="ResNet layer3 conv2 + bn2 + act2"))
    if quick:
        seen, keep = {}, []
        for c in cases:
            seen[c["experiment"]] = seen.get(c["experiment"], 0) + 1
            if seen[c["experiment"]] <= 2:
                keep.append(c)
        cases = keep
    return cases


# =============================================================================
# 6. Energy run
# =============================================================================
def bench_J_per_img(model, batch):
    """Whole-model energy per image from the newest bench_*/bench.csv (for the closure check)."""
    for path in sorted(glob.glob(os.path.join(RESULTS, "bench_*", "bench.csv")), key=os.path.getmtime, reverse=True):
        b = pd.read_csv(path)
        b = b[(b.model == model) & (b.batch_size == batch) & (b.status == "ok")]
        if len(b):
            return b.J_per_img.mean(), 1e6 / b.img_per_s.mean(), path
    return float("nan"), float("nan"), ""


def save(rows, path):
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)
    return df


def energy_run(a):
    os.makedirs(a.out, exist_ok=True)
    power = Power()
    idle = power.idle_W()
    info = {"device": torch.cuda.get_device_name(0) if DEV == "cuda" else "cpu", "torch": torch.__version__,
            "cuda": torch.version.cuda, "batch": a.batch, "idle_W_start": idle, "measure_s": a.measure_s,
            "replay_s": REPLAY_S, "cold_bytes": COLD_BYTES, "tf32": True, "cudnn_benchmark": True}
    print(f"device {info['device']} | idle {idle:.0f} W | batch {a.batch} | out {a.out}", flush=True)
    ops, kerns, exps, closure = [], [], [], []
    for m in a.models:
        print(f"\n=== {m}: recording one forward pass", flush=True)
        cases = model_cases(m, a.batch)
        print(f"  {len(cases)} distinct ops", flush=True)
        for c in cases:
            row, k = measure(c, power, idle, a.measure_s)
            ops.append(row)
            kerns += k
            print(f"  {c['id']} x{c['count_per_forward']:<3} {c['aten_op'][:34]:34s} {row.get('us_call', float('nan')):9.1f} us "
                  f"{row.get('J_call', float('nan')) * 1e3:9.3f} mJ {row.get('power_W', float('nan')):5.0f} W | {row['kernels'][:70]}",
                  flush=True)
        df = save(ops, os.path.join(a.out, "ops.csv"))
        save(kerns, os.path.join(a.out, "kernels.csv"))
        d = df[df.model == m]
        ok = d[d.us_call.notna()] if "us_call" in d else d.iloc[0:0]
        jb, usb, src = bench_J_per_img(m, a.batch)
        if len(ok):
            j_img = (ok.count_per_forward * ok.J_call).sum() / a.batch if "J_call" in ok else float("nan")
            us_img = (ok.count_per_forward * ok.us_call).sum() / a.batch
            closure.append({"model": m, "batch": a.batch, "ops_measured": len(ok), "ops_failed": len(d) - len(ok),
                            "sum_ops_J_per_img": j_img, "bench_J_per_img": jb, "ratio_J": j_img / jb,
                            "sum_ops_us_per_img": us_img, "bench_us_per_img": usb, "ratio_time": us_img / usb,
                            "bench_file": src})
            save(closure, os.path.join(a.out, "closure.csv"))
            print(f"  closure: sum of ops {j_img:.4f} J/img vs whole model {jb:.4f} J/img | "
                  f"{us_img:.1f} vs {usb:.1f} us/img", flush=True)
    if not a.skip_experiments:
        print("\n=== experiments", flush=True)
        for c in experiment_cases(a.batch, a.quick):
            row, k = measure(c, power, idle, a.measure_s)
            exps.append(row)
            kerns += k
            print(f"  {c['id']:42s} {row.get('us_call', float('nan')):9.1f} us {row.get('J_call', float('nan')) * 1e3:9.3f} mJ "
                  f"{row.get('power_W', float('nan')):5.0f} W {row.get('TFLOPs', float('nan')):6.1f} TFLOP/s | {row['kernels'][:60]}",
                  flush=True)
            save(exps, os.path.join(a.out, "experiments.csv"))
            save(kerns, os.path.join(a.out, "kernels.csv"))
    info["idle_W_end"] = power.idle_W()
    with open(os.path.join(a.out, "run_info.json"), "w") as f:
        json.dump(info, f, indent=1)
    failed = [r["id"] + ": " + r["error"] for r in ops + exps if r.get("error")]
    no_graph = [r["id"] for r in ops + exps if r.get("cuda_graph") is False and DEV == "cuda"]
    print(f"\nsaved in {a.out}", flush=True)
    if no_graph:
        print(f"NOTE: {len(no_graph)} cases ran without CUDA graph (eager loop): {no_graph}", flush=True)
    if failed:
        print(f"FAILED: {len(failed)} of {len(ops) + len(exps)} cases did not run:", *failed, sep="\n  ", flush=True)
        sys.exit(1)
    print("STEP 1 OK: every case measured", flush=True)


# =============================================================================
# 7. Nsight Compute run: hardware counters for exactly the same cases
# =============================================================================
MARKER = "spin_kernel"     # torch.cuda._sleep launches this tiny kernel; it separates the cases in the ncu list


def assign_cases(df, ids):
    """ncu kernel list (in run order) -> case id and position of each kernel; marker kernels dropped."""
    case, pos, case_col, pos_col = -1, 0, [], []
    for kname in df["Kernel Name"]:
        if MARKER in kname:
            case, pos = case + 1, 0
            case_col.append(None)
        else:
            case_col.append(ids[case] if 0 <= case < len(ids) else None)
            pos += 1
        pos_col.append(pos)
    out = df.assign(id=case_col, pos=pos_col)
    if case + 1 != len(ids):
        print(f"  WARNING: {case + 1} marker kernels for {len(ids)} cases: case ids may be shifted", flush=True)
    return out[out.id.notna()]


def ncu_target(target, batch, quick):
    """Runs under ncu: every case once, each in its own profiled range, after a marker kernel."""
    cases = experiment_cases(batch, quick) if target == "experiments" else model_cases(target, batch)
    with torch.inference_mode():
        for c in cases:
            f = None
            try:
                f = c["build"]()
                f()                             # warm-up: cuDNN picks its algorithm (not profiled)
                f()
            except Exception as e:
                f = None
                print(f"case {c['id']} failed: {e}", flush=True)
            sync()
            torch.cuda.profiler.start()         # ncu records only inside start() ... stop()
            torch.cuda._sleep(100)              # marker kernel: "a new case starts here" (also for failed cases)
            if f is not None:
                f()
            sync()
            torch.cuda.profiler.stop()
            del f
            torch.cuda.empty_cache()
    with open(os.environ["OPBENCH_CASES"], "w") as f:
        json.dump([c["id"] for c in cases], f)


def copy_only_cases(folder):
    """Cases whose only GPU work is a driver Memcpy/Memset (no kernel, so nothing for Nsight Compute to measure)."""
    k = pd.read_csv(os.path.join(folder, "kernels.csv"))
    drv = k.kernel.str.startswith(("Memcpy", "Memset"))
    return set(k.id) - set(k[~drv].id)


def ncu_run(a):
    import ncu_vision as nv
    ncu, version = nv.find_ncu()
    metrics = nv.usable_metrics(ncu)
    rep_dir = os.path.join(a.out, "reports")
    os.makedirs(rep_dir, exist_ok=True)
    targets = list(a.models) + ([] if a.skip_experiments else ["experiments"])
    per_kernel, problems = [], []
    for t in targets:
        name = t.split(".")[0]
        sets = {}
        for mset, mlist in metrics.items():
            rep = os.path.join(rep_dir, f"{name}_{mset}")
            ids_file = rep + "_cases.json"
            cmd = [ncu, "--profile-from-start", "off", "--metrics", ",".join(mlist), "--force-overwrite", "-o", rep]
            if mset == "memory":
                cmd += ["--cache-control", "none"]
            cmd += [sys.executable, os.path.abspath(__file__), "--ncu-target", t, "--batch", str(a.batch)]
            cmd += ["--quick"] if a.quick else []
            t0 = time.time()
            p = subprocess.run(cmd, capture_output=True, text=True, cwd=HERE, env={**os.environ, "OPBENCH_CASES": ids_file})
            report = next((rep + e for e in (".ncu-rep", ".ncu-repz") if os.path.exists(rep + e)), None)
            if p.returncode != 0 or report is None or not os.path.exists(ids_file):
                print(f"  {name} {mset}: ncu FAILED\n{(p.stdout + p.stderr)[-2000:]}", flush=True)
                problems.append(f"{name} {mset}: ncu run failed")
                continue
            with open(rep + ".csv", "w") as f:
                subprocess.run([ncu, "--import", report, "--csv", "--page", "raw", "--print-units", "base",
                                "--print-kernel-base", "demangled"], stdout=f, check=True)
            df = nv.read_ncu_csv(rep + ".csv")
            if df.empty:
                print(f"  {name} {mset}: ncu report has no kernels", flush=True)
                problems.append(f"{name} {mset}: report has no kernels")
                continue
            ids = json.load(open(ids_file))
            n_markers = int(df["Kernel Name"].str.contains(MARKER).sum())
            if n_markers != len(ids):
                problems.append(f"{name} {mset}: {n_markers} markers for {len(ids)} cases (cannot map kernels to ops)")
                continue
            df = assign_cases(df.sort_values("ID").reset_index(drop=True), ids).rename(columns=nv.SHORT)
            df["kernel"] = df["Kernel Name"].map(short_kernel_name)
            sets[mset] = df.drop(columns=["Kernel Name"])
            print(f"  {name} {mset}: {len(df)} kernels in {len(ids)} cases, {time.time() - t0:.0f} s", flush=True)
        if not sets:
            continue
        mem, comp = sets.get("memory"), sets.get("compute")
        if mem is not None and comp is not None:
            keep = [c for c in comp.columns if c not in mem.columns or c in ("id", "pos", "kernel")]
            k = mem.merge(comp[keep], on=["id", "pos"], how="outer", suffixes=("", "_compute"))
            k.loc[k.kernel.isna(), "kernel"] = k.kernel_compute
            k["same_kernel_both_runs"] = k.kernel == k.kernel_compute
            k = k.drop(columns=["kernel_compute"])
        else:
            k = mem if mem is not None else comp
        k.insert(0, "target", t)
        per_kernel.append(k)
    if not per_kernel:
        sys.exit("ncu produced nothing")
    k = nv.add_derived(pd.concat(per_kernel, ignore_index=True))
    k["kind"] = k.kernel.map(kernel_kind)
    k.to_csv(os.path.join(a.out, "ncu_kernels.csv"), index=False)

    def wavg(d, col):
        d = d[d[col].notna()] if col in d else d.iloc[0:0]
        return (d[col] * d.time_ns).sum() / d.time_ns.sum() if len(d) and d.time_ns.sum() > 0 else float("nan")
    rows = []
    for cid, d in k.groupby("id", sort=False):
        r = {"id": cid, "target": d.target.iloc[0], "n_kernels": len(d), "ncu_time_us": d.time_ns.sum() / 1000,
             "dram_MB": d.dram_MB.sum() if "dram_MB" in d else float("nan")}
        for col in ["l2_hit_pct", "sm_busy_pct", "dram_busy_pct", "tensor_pct", "fma_pct", "occupancy_pct"]:
            r[col] = wavg(d, col)
        sm, dram = r["sm_busy_pct"], r["dram_busy_pct"]
        r["bound"] = ("compute-bound" if sm >= nv.BUSY and sm >= dram else "memory-bound" if dram >= nv.BUSY
                      else "latency-bound") if sm == sm and dram == dram else ""
        rows.append(r)
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "ncu_ops.csv"), index=False)
    with open(os.path.join(a.out, "ncu_info.json"), "w") as f:
        json.dump({"ncu": version, "metrics": metrics}, f, indent=1)
    print(f"saved ncu_ops.csv and ncu_kernels.csv in {a.out}", flush=True)
    measured = set(pd.read_csv(os.path.join(a.out, "ncu_ops.csv")).id)
    copy_only = copy_only_cases(a.out)
    for f in ("ops.csv", "experiments.csv"):
        path = os.path.join(a.out, f)
        if os.path.exists(path):
            missing = set(pd.read_csv(path).id) - measured
            if missing & copy_only:
                print(f"NOTE: {len(missing & copy_only)} cases in {f} run only driver Memcpy/Memset (not kernels; Nsight "
                      f"Compute cannot measure them; their time and energy are measured): {sorted(missing & copy_only)}", flush=True)
            if missing - copy_only:
                problems.append(f"{len(missing - copy_only)} cases from {f} have no ncu counters: {sorted(missing - copy_only)[:20]}")
    if problems:
        print("FAILED: Nsight step incomplete:", *problems, sep="\n  ", flush=True)
        sys.exit(1)
    print("STEP 2 OK: counters for every case", flush=True)


# =============================================================================
# 8. Main
# =============================================================================
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=MODELS)
    p.add_argument("--batch", type=int, default=BATCH)
    p.add_argument("--measure-s", type=float, default=MEASURE_S)
    p.add_argument("--skip-experiments", action="store_true")
    p.add_argument("--only-experiments", action="store_true")
    p.add_argument("--quick", action="store_true", help="short measurements, 2 cases per experiment")
    p.add_argument("--ncu", action="store_true", help="hardware counters (Nsight Compute) instead of energy")
    p.add_argument("--ncu-target", help=argparse.SUPPRESS)
    p.add_argument("--out", default=os.path.join(RESULTS, f"opbench_{os.environ.get('SLURM_JOB_ID', time.strftime('%Y%m%d-%H%M'))}"))
    a = p.parse_args()
    if a.quick:
        a.measure_s = min(a.measure_s, 0.5)
    if a.only_experiments:
        a.models = []
    if a.ncu_target:
        ncu_target(a.ncu_target, a.batch, a.quick)
    elif a.ncu:
        ncu_run(a)
    else:
        energy_run(a)


if __name__ == "__main__":
    main()
