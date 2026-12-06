"""
Nsight Compute (ncu): hardware-counter measurements per GPU kernel.

Measures what profile_vision.py can only estimate, for every kernel of one forward pass:
  - bytes really read from / written to main GPU memory (DRAM), and the L2 cache hit rate
  - how busy the tensor cores and the normal FP32 units (FMA pipe) were
  - how busy the SMs and the DRAM were (% of peak) -> a MEASURED compute-/memory-/latency-bound verdict

Same settings as the other scripts: timm models at timm's eval size, FP32 with TF32 math,
cudnn.benchmark, eager PyTorch. Random weights (pretrained=False): weights do not change
which kernels run, and nothing has to be downloaded.

Every (model, batch size) is measured twice, with two small metric sets, so each set needs few
replay passes:
  memory  : time, DRAM bytes, L2 hit rate. Cache NOT flushed between kernels (--cache-control none),
            so each kernel finds the cache as the previous kernel left it, like in a normal run.
  compute : SM busy %, DRAM busy %, tensor-core busy %, FMA busy %, occupancy.
Kernel durations under ncu are at ncu's fixed clock and with replay overhead: use them for shares
inside a run, not as speed results (those come from bench_vision.py).

Needs ncu inside the container and permission to read GPU performance counters. The script
checks both first and stops with a clear message if either is missing.

Output: helma_bench/results/v2.2_results/ncu_<jobid>/
  ncu_kernels.csv   one row per kernel: model, batch, kernel, kernel type, layer role(s), metrics
  run_info.json     ncu version, GPU, metrics used, replay passes per run
  reports/          raw .ncu-rep files (open in the Nsight Compute GUI) and their CSV exports
Run:   python ncu_vision.py                                              (default plan, ~1-2 h)
       python ncu_vision.py --models resnet50.a1_in1k --batches 1        (5-minute check)
Plots: python plot_ncu.py ../results/v2.2_results/ncu_<jobid>
"""
import argparse
import difflib
import glob
import io
import json
import os
import re
import shutil
import subprocess
import sys
import time

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.normpath(os.path.join(HERE, "..", "results", "v2.2_results"))

# ---------------------------------------------------------------- settings
MODELS = [  # ViT-B IN-21k is left out: same network and kernels as ViT-B IN-1k
    "resnet50.a1_in1k",
    "convnext_tiny.in12k_ft_in1k",
    "tf_efficientnetv2_s.in21k_ft_in1k",
    "swin_tiny_patch4_window7_224.ms_in1k",
    "vit_small_patch16_224.augreg_in21k_ft_in1k",
    "vit_base_patch16_224.augreg_in1k",
]
BATCHES = [1, 256]
EXTRA = {"tf_efficientnetv2_s.in21k_ft_in1k": [8, 16, 32, 64]}   # the energy bump at batch 32 (cache?)
WARMUP_PASSES = 3   # not profiled: cuDNN picks its algorithms here

METRICS = {
    "memory": [
        "gpu__time_duration.sum",                                        # kernel time (ns)
        "dram__bytes_read.sum",                                          # bytes read from main memory
        "dram__bytes_write.sum",                                         # bytes written to main memory
        "lts__t_sector_hit_rate.pct",                                    # L2 cache hit rate
    ],
    "compute": [
        "gpu__time_duration.sum",
        "sm__throughput.avg.pct_of_peak_sustained_elapsed",              # SMs busy, % of peak
        "dram__throughput.avg.pct_of_peak_sustained_elapsed",            # DRAM busy, % of peak
        # tensor-core metrics are added from ncu's own metric list (names differ between versions)
        "sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active",   # normal FP32 units (FMA)
        "sm__warps_active.avg.pct_of_peak_sustained_active",             # occupancy
    ],
}
# Used if the list of available metrics cannot be read: standard on every recent GPU
SAFE = {"gpu__time_duration.sum", "dram__bytes_read.sum", "dram__bytes_write.sum", "lts__t_sector_hit_rate.pct",
        "sm__throughput.avg.pct_of_peak_sustained_elapsed", "dram__throughput.avg.pct_of_peak_sustained_elapsed"}
SHORT = {  # metric -> column name in ncu_kernels.csv
    "gpu__time_duration.sum": "time_ns",
    "dram__bytes_read.sum": "dram_read_B",
    "dram__bytes_write.sum": "dram_write_B",
    "lts__t_sector_hit_rate.pct": "l2_hit_pct",
    "sm__throughput.avg.pct_of_peak_sustained_elapsed": "sm_busy_pct",
    "dram__throughput.avg.pct_of_peak_sustained_elapsed": "dram_busy_pct",
    "sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active": "fma_pct",
    "sm__warps_active.avg.pct_of_peak_sustained_active": "occupancy_pct",
}
BUSY = 60  # % of peak; ncu's own rule: both SM and DRAM below 60 % of peak "typically indicate latency issues"


# ---------------------------------------------------------------- the program ncu runs
def target(model_name, batch):
    """One profiled forward pass (run under ncu)."""
    import torch
    from profile_vision import load_model   # same model + image size + TF32/cuDNN settings as the profile
    model, img = load_model(model_name, pretrained=False)
    x = torch.randn(batch, 3, img, img, device="cuda")
    with torch.inference_mode():
        for _ in range(WARMUP_PASSES):
            model(x)
        torch.cuda.synchronize()
        torch.cuda.profiler.start()           # ncu records only between start() and stop()
        model(x)
        torch.cuda.synchronize()
        torch.cuda.profiler.stop()


# ---------------------------------------------------------------- ncu helpers
def find_ncu():
    """ncu inside the container + a 1-kernel test that the GPU counters may be read."""
    ncu = shutil.which("ncu") or next(iter(sorted(glob.glob("/usr/local/cuda*/bin/ncu")
                                                  + glob.glob("/opt/nvidia/nsight-compute/*/ncu"))), None)
    if not ncu:
        sys.exit("STOP: ncu (Nsight Compute) was not found in this container. Nothing was measured.")
    test = subprocess.run([ncu, "--metrics", "gpu__time_duration.sum", sys.executable, "-c",
                           "import torch; torch.ones(8, device='cuda').sum().item()"],
                          capture_output=True, text=True)
    out = test.stdout + test.stderr
    if "ERR_NVGPUCTRPERM" in out:
        sys.exit("STOP: no permission to read GPU performance counters (ERR_NVGPUCTRPERM).\n"
                 "Ask NHR@FAU support (support-hpc@fau.de) to enable GPU counter access for your jobs.")
    if test.returncode != 0 or "gpu__time_duration" not in out:
        sys.exit("STOP: the ncu test run failed:\n" + out[-3000:])
    version = subprocess.run([ncu, "--version"], capture_output=True, text=True).stdout.strip().splitlines()
    return ncu, (version[-1] if version else "?")


def usable_metrics(ncu):
    """Keep only metrics this GPU/ncu version offers (an unknown metric would stop ncu).
    Tensor-core activity: every 'sm__pipe_tensor*_cycles_active' metric this ncu offers
    (e.g. one for all tensor work, or separate ones for mma / wgmma)."""
    listing = subprocess.run([ncu, "--query-metrics"], capture_output=True, text=True).stdout
    names = set(re.findall(r"^([a-z0-9]+__[a-z0-9_]+)", listing, flags=re.M))
    for base in sorted(n for n in names if re.fullmatch(r"sm__pipe_tensor\w*_cycles_active", n)):
        metric = base + ".avg.pct_of_peak_sustained_active"
        SHORT[metric] = "tensor_" + (base[len("sm__pipe_tensor_"):-len("_cycles_active")] or "all") + "_pct"
        if metric not in METRICS["compute"]:
            METRICS["compute"].append(metric)
    print(f"  tensor-core metrics found: {[SHORT[m] for m in METRICS['compute'] if SHORT.get(m, '').startswith('tensor_')]}",
          flush=True)
    keep = {}
    for mset, wanted in METRICS.items():
        if len(names) >= 50:
            keep[mset] = [m for m in wanted if m.split(".")[0] in names]
        else:                                  # list unreadable: only the standard ones
            keep[mset] = [m for m in wanted if m in SAFE]
        dropped = sorted(set(wanted) - set(keep[mset]))
        if dropped:
            print(f"  metrics not available, skipped ({mset}): {dropped}", flush=True)
    return keep


def read_ncu_csv(path):
    """ncu --csv --page raw export -> one row per kernel, numbers as floats."""
    with open(path) as f:
        lines = f.read().splitlines()
    start = next((i for i, line in enumerate(lines) if line.startswith('"ID"')), None)
    if start is None:
        return pd.DataFrame()
    df = pd.read_csv(io.StringIO("\n".join(lines[start:])), dtype=str)
    df = df[df["ID"].fillna("").str.strip() != ""]            # drop the units row
    for c in df.columns:
        if c in SHORT:
            df[c] = pd.to_numeric(df[c].str.replace(",", "", regex=False), errors="coerce")
    df["ID"] = df["ID"].astype(int)
    return df


def run_ncu(ncu, model, batch, mset, metrics, rep_dir):
    """Profile one forward pass with one metric set. Returns (kernel table, replay passes) or (None, log)."""
    rep = os.path.join(rep_dir, f"{model.replace('/', '_')}_bs{batch}_{mset}")
    cmd = [ncu, "--profile-from-start", "off", "--metrics", ",".join(metrics), "--force-overwrite", "-o", rep]
    if mset == "memory":
        cmd += ["--cache-control", "none"]
    cmd += [sys.executable, os.path.abspath(__file__), "--target", model, "--batch", str(batch)]
    p = subprocess.run(cmd, capture_output=True, text=True, cwd=HERE)
    log = p.stdout + p.stderr
    report = next((rep + ext for ext in (".ncu-rep", ".ncu-repz") if os.path.exists(rep + ext)), None)  # repz = compressed
    if p.returncode != 0 or report is None:
        return None, log
    with open(rep + ".csv", "w") as f:
        subprocess.run([ncu, "--import", report, "--csv", "--page", "raw", "--print-units", "base",
                        "--print-kernel-base", "demangled"], stdout=f, check=True)
    passes = sorted({int(n) for n in re.findall(r"(\d+) pass", log)})
    return read_ncu_csv(rep + ".csv"), passes


# ---------------------------------------------------------------- combining the two metric sets
def combine(mem, comp, model, batch):
    """One row per kernel (from the memory run), with the compute run's metrics added.
    The two runs are separate program runs, and cuDNN can pick a different algorithm for a few
    layers in each. So the two kernel lists are lined up by name (like a 'diff'): kernels that
    appear in both get both metric sets; a kernel that only one run used keeps its own metrics only."""
    from profile_vision import kernel_kind, short_kernel_name
    mem = mem.sort_values("ID").reset_index(drop=True)
    comp = comp.sort_values("ID").reset_index(drop=True)
    rows = mem.rename(columns=SHORT)[["ID", "Kernel Name"] + [SHORT[c] for c in mem.columns if c in SHORT]]
    comp_cols = {c: SHORT[c] for c in comp.columns if c in SHORT and c != "gpu__time_duration.sum"}
    match = difflib.SequenceMatcher(None, list(mem["Kernel Name"]), list(comp["Kernel Name"]), autojunk=False)
    pairs = {blk.a + j: blk.b + j for blk in match.get_matching_blocks() for j in range(blk.size)}
    for c, short in comp_cols.items():
        rows[short] = [comp.at[pairs[i], c] if i in pairs else float("nan") for i in range(len(rows))]
    if len(pairs) < len(rows):
        print(f"  {len(rows) - len(pairs)} of {len(rows)} kernels only in the memory run "
              f"(cuDNN chose differently): their compute metrics are empty", flush=True)
    rows["kernel"] = rows["Kernel Name"].map(short_kernel_name)
    rows["kind"] = rows["Kernel Name"].map(kernel_kind)
    rows.insert(0, "batch_size", batch)
    rows.insert(0, "model", model)
    return rows.drop(columns=["Kernel Name"])


def add_derived(df):
    df["time_us"] = df.time_ns / 1000
    df["dram_MB"] = (df.dram_read_B + df.dram_write_B) / 1e6
    df["dram_GBps"] = (df.dram_read_B + df.dram_write_B) / df.time_ns        # bytes per ns = GB/s
    tensor = [c for c in df.columns if c.startswith("tensor_") and c.endswith("_pct") and c != "tensor_pct"]
    if "tensor_all_pct" in tensor:
        df["tensor_pct"] = df["tensor_all_pct"]
    elif tensor:
        df["tensor_pct"] = df[tensor].fillna(0).sum(axis=1).where(df[tensor].notna().any(axis=1))
    if {"sm_busy_pct", "dram_busy_pct"} <= set(df.columns):
        sm, dram = df.sm_busy_pct, df.dram_busy_pct
        df["bound"] = "latency-bound"
        df.loc[(sm >= BUSY) & (sm >= dram), "bound"] = "compute-bound"
        df.loc[(dram >= BUSY) & (dram > sm), "bound"] = "memory-bound"
        df.loc[sm.isna() | dram.isna(), "bound"] = ""
    return df


def add_roles(df, profile_dir):
    """Layer role(s) of each kernel, looked up by name in profile_vision's kernels.csv (same model and batch)."""
    path = os.path.join(profile_dir, "kernels.csv") if profile_dir else None
    if not path or not os.path.exists(path):
        df["role"] = ""
        return df
    k = pd.read_csv(path, usecols=["model", "batch_size", "kernel", "role"])
    roles = k.groupby(["model", "batch_size", "kernel"]).role.agg(lambda r: ";".join(sorted(set(r)))).reset_index()
    df = df.drop(columns=["role"], errors="ignore").merge(roles, on=["model", "batch_size", "kernel"], how="left")
    df["role"] = df.role.fillna("")
    return df


# ---------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--target", help=argparse.SUPPRESS)          # internal: the program ncu runs
    p.add_argument("--batch", type=int, help=argparse.SUPPRESS)
    p.add_argument("--models", nargs="+", default=MODELS)
    p.add_argument("--batches", nargs="+", type=int, default=BATCHES)
    p.add_argument("--profile", help="profile_vision results folder, to label kernels with layer roles "
                                     "(default: newest profile_* folder)")
    p.add_argument("--out", default=os.path.join(RESULTS, f"ncu_{os.environ.get('SLURM_JOB_ID', time.strftime('%Y%m%d-%H%M'))}"))
    a = p.parse_args()
    if a.target:
        target(a.target, a.batch)
        return

    ncu, version = find_ncu()
    print(f"ncu: {ncu} ({version}) - GPU counters readable", flush=True)
    metrics = usable_metrics(ncu)
    rep_dir = os.path.join(a.out, "reports")
    os.makedirs(rep_dir, exist_ok=True)
    profile_dir = a.profile or next(iter(sorted(glob.glob(os.path.join(RESULTS, "profile_*")),
                                                key=os.path.getmtime, reverse=True)), None)
    plan = [(m, b) for m in a.models for b in sorted(set(a.batches) | set(EXTRA.get(m, []) if a.batches == BATCHES else []))]
    info = {"ncu": version, "metrics": metrics, "columns": {m: SHORT.get(m) for ms in metrics.values() for m in ms},
            "profile_roles_from": profile_dir, "runs": []}

    tables = []
    for i, (model, batch) in enumerate(plan, 1):
        t0 = time.time()
        res = {}
        for mset in ("memory", "compute"):
            table, passes = run_ncu(ncu, model, batch, mset, metrics[mset], rep_dir)
            if table is None or table.empty:
                print(f"[{i}/{len(plan)}] {model} bs {batch}: ncu {mset} run FAILED\n{(passes or '')[-3000:]}", flush=True)
                break
            res[mset] = table
            info["runs"].append({"model": model, "batch": batch, "set": mset, "kernels": len(table), "passes": passes})
        if len(res) == 2:
            tables.append(combine(res["memory"], res["compute"], model, batch))
            print(f"[{i}/{len(plan)}] {model} bs {batch}: {len(res['memory'])} kernels, "
                  f"{time.time() - t0:.0f} s", flush=True)
            df = add_roles(add_derived(pd.concat(tables, ignore_index=True)), profile_dir)
            df.to_csv(os.path.join(a.out, "ncu_kernels.csv"), index=False)      # saved after every run
        with open(os.path.join(a.out, "run_info.json"), "w") as f:
            json.dump(info, f, indent=1)
    print(f"\nresults: {a.out}/ncu_kernels.csv" if tables else "\nnothing measured")


if __name__ == "__main__":
    main()
