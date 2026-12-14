"""
Figures and tables from an opbench_<jobid> folder (opbench_vision.py output). No GPU needed.

  energy_by_kind.png     energy per image of each model, split by kernel type (each op's energy is split
                         over its kernels by their time)
  roofline_ops.png       one panel per model: every op that does matrix maths, at its measured FLOPs per byte
                         (Nsight DRAM bytes if available, else ideal bytes) and achieved TFLOP/s;
                         dot size = share of the model's energy; the 3 most energy-hungry ops are named
  exp_<experiment>.png   one figure per experiment
  top_ops.csv            the 10 most energy-hungry ops of each model: code line, kernels, mJ per image, bound
  closure.csv            (already written by the run) is printed

  story/                 the presentation, one figure per slide, in drill-down order:
    01_energy_per_model      energy per image of each model (+ ImageNet accuracy reported by timm)
    02_power_and_time        energy = power x time: power is about the same, time is what differs
    03_closure               sum of all ops measured alone vs the whole model: the split can be trusted
    04_energy_by_layer       which layers use the energy
    05_energy_by_bound       what limits that energy: tensor cores, FP32 units, memory bandwidth, latency
    06_roofline              every op with matrix maths against the hardware limits
    07_energy_by_library     who ran it (cuDNN, cuBLAS, PyTorch's own kernels, ...) and how close to the hardware limit
    08_top_ops_<model>       per model: the ops that cost most, from timm code line to kernel
    09_code_* ... 16_code_*  the GPU code that ran (PyTorch source / decoded cuDNN, cuBLAS kernels), line by line:
                             memory reads, maths, writes, bookkeeping; next to its measured time, energy, counters
    17_E1 ... 25_E9          experiments: one parameter changed, its effect on FLOPs, time and energy

Run:  python plot_opbench.py ../results/v2.2_results/opbench_<jobid>
"""
import glob
import os
import re
import shutil
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402

from plot_profile import GROUP_COLOR, GROUPS, KIND_COLOR, KINDS, MODELS, ROLE_TO_GROUP  # noqa: E402  same names and colours

PEAK_TF32, PEAK_FP32, BW = 535.3, 66.9, 2.396     # TFLOP/s, TFLOP/s, TB/s (H100, 1980 MHz)
plt.rcParams.update({"font.size": 10.5, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e5e0", "axes.axisbelow": True, "axes.titlelocation": "left",
                     "savefig.dpi": 200, "savefig.bbox": "tight"})


def load(folder):
    ops = pd.read_csv(os.path.join(folder, "ops.csv")) if os.path.exists(os.path.join(folder, "ops.csv")) else pd.DataFrame()
    exps = pd.read_csv(os.path.join(folder, "experiments.csv")) if os.path.exists(os.path.join(folder, "experiments.csv")) else pd.DataFrame()
    kern = pd.read_csv(os.path.join(folder, "kernels.csv")) if os.path.exists(os.path.join(folder, "kernels.csv")) else pd.DataFrame()
    ncu_path = os.path.join(folder, "ncu_ops.csv")
    ncu = pd.read_csv(ncu_path) if os.path.exists(ncu_path) else pd.DataFrame()
    for df in (ops, exps):
        if len(df) and len(ncu):
            cols = ["dram_MB", "bound", "tensor_pct", "fma_pct", "l2_hit_pct", "sm_busy_pct", "dram_busy_pct"]
            df[cols] = df[["id"]].merge(ncu[["id"] + cols], on="id", how="left")[cols].values
            for c in cols:
                if c != "bound":
                    df[c] = pd.to_numeric(df[c])
    for df in (ops, exps):
        if len(df) and "J_call" in df:
            df["mJ_per_img"] = df.J_call * 1e3 / df.images_per_call
            df["us_per_img"] = df.us_call / df.images_per_call
    if len(ops):
        ops["mJ_per_img_model"] = ops.mJ_per_img * ops.count_per_forward       # this op's part of one image
        ops["share_pct"] = 100 * ops.mJ_per_img_model / ops.groupby("model").mJ_per_img_model.transform("sum")
    return ops, exps, kern


def kind_split(ops, kern):
    """mJ per image of each model per kernel type: each op's energy split over its kernels by kernel time."""
    k = kern[kern.id.isin(ops.id)].copy() if len(kern) else pd.DataFrame(columns=["id", "kind", "us"])
    k["us"] = k.us.fillna(0)
    frac = k.groupby(["id", "kind"]).us.sum() / k.groupby("id").us.sum()
    frac = frac.rename("frac").reset_index()
    m = ops[["id", "model", "mJ_per_img_model"]].merge(frac, on="id", how="left")
    m["kind"] = m.kind.fillna("other")
    m["frac"] = m.frac.fillna(1.0)
    m["mJ"] = m.mJ_per_img_model * m.frac
    return m.pivot_table(index="model", columns="kind", values="mJ", aggfunc="sum").fillna(0)


def energy_by_kind(ops, kern, out):
    t = kind_split(ops, kern)
    order = [m for m in MODELS if m in t.index][::-1]
    t = t.loc[order]
    fig, ax = plt.subplots(figsize=(11, 0.6 * len(order) + 1.8))
    left = np.zeros(len(t))
    for kind in [k for k in KINDS if k in t.columns]:
        ax.barh(range(len(t)), t[kind], left=left, color=KIND_COLOR[kind], edgecolor="white", height=0.7, label=kind)
        left += t[kind].values
    for i, tot in enumerate(left):
        ax.text(tot, i, f"  {tot:.0f} mJ", va="center", fontsize=9.5)
    ax.set_yticks(range(len(t)), [MODELS[m] for m in order])
    ax.set_xlabel("Energy per image (mJ), sum over all ops measured alone, batch 256")
    ax.legend(ncol=4, fontsize=9, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22))
    ax.grid(axis="y", visible=False)
    ax.set_title("Where each model's energy goes, by kernel type")
    fig.savefig(os.path.join(out, "energy_by_kind.png"))
    plt.close(fig)


def short_label(r):
    what = r.get("conv_type") if isinstance(r.get("conv_type"), str) else r.aten_op.split(".")[1]
    return f"{r.role} ({what})"


def roofline(ops, kern, out):
    main = kern.loc[kern.groupby("id").us.idxmax().dropna()].set_index("id").kind if len(kern) else pd.Series(dtype=str)
    d = ops[(ops.gflops > 0) & ops.TFLOPs.notna()].copy()
    d["ai"] = d.gflops * 1e3 / d.dram_MB          # measured bytes only
    d["kind"] = d.id.map(main).fillna(d.get("main_kernel_kind", "other")).replace("", "other")
    models = [m for m in MODELS if m in set(ops.model)]
    cols = 3
    rows = int(np.ceil(len(models) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(16, 5.2 * rows), squeeze=False)
    x = np.logspace(-2, 3.3, 200)
    used = set()
    for ax, m in zip(axes.flat, models):
        ax.plot(x, np.minimum(PEAK_TF32, BW * x), color="#3d3d3a", lw=1.8)
        ax.plot(x, np.minimum(PEAK_FP32, BW * x), color="#9a9a96", lw=1.2, ls="--")
        p = d[d.model == m]
        for kind, g in p.groupby("kind"):
            used.add(kind)
            ax.scatter(g.ai, g.TFLOPs, s=20 + 12 * g.share_pct, color=KIND_COLOR.get(kind, "#8a8984"),
                       edgecolor="white", lw=0.8, alpha=0.9, zorder=3)
        key = []
        for i, (_, r) in enumerate(p.nlargest(3, "share_pct").iterrows(), 1):   # number the 3 biggest, list them
            ax.annotate(str(i), (r.ai, r.TFLOPs), xytext=(-4 + 9 * i, 9), textcoords="offset points",
                        fontsize=9, fontweight="bold", ha="center")
            key.append(f"{i}  {short_label(r)}: {r.share_pct:.0f}% of energy")
        ax.text(0.98, 0.04, "\n".join(key), transform=ax.transAxes, ha="right", va="bottom", fontsize=8.5,
                bbox=dict(facecolor="white", edgecolor="#d3d1c7", boxstyle="round,pad=0.4"))
        no_maths = ops[(ops.model == m) & ~(ops.gflops > 0)].share_pct.sum()
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(0.01, 2000)
        ax.set_ylim(0.01, 800)
        ax.set_title(f"{MODELS[m]}  ·  {no_maths:.0f}% of energy in ops with no matrix maths (not shown)", fontsize=10.5)
        ax.set_xlabel("FLOPs per byte of memory traffic")
        ax.set_ylabel("Achieved TFLOP/s")
    for ax in axes.flat[len(models):]:
        ax.axis("off")
    handles = [plt.Line2D([], [], marker="o", ls="", color=KIND_COLOR.get(k, "#8a8984"), ms=8, label=k)
               for k in KINDS if k in used]
    handles += [plt.Line2D([], [], color="#3d3d3a", lw=1.8, label="tensor-core roof 535 TFLOP/s / memory roof 2.4 TB/s"),
                plt.Line2D([], [], color="#9a9a96", lw=1.2, ls="--", label="FP32-unit roof 67 TFLOP/s")]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.03))
    fig.suptitle("Every op with matrix maths, measured alone at batch 256  ·  bytes measured by Nsight Compute  ·  "
                 "dot size = share of energy",
                 x=0.01, ha="left", fontsize=12.5)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    fig.savefig(os.path.join(out, "roofline_ops.png"))
    plt.close(fig)


EXP_TITLE = {
    "E1_conv_groups": "E1  3×3 conv, 256 channels: only `groups` changes (1 = regular … 256 = depthwise)",
    "E2_kernel_size": "E2  Filter size 3, 5, 7: regular vs depthwise conv",
    "E3_pointwise_width": "E3  1×1 conv: only the channel width changes (32 … 2048)",
    "E4_layout": "E4  Same convs, memory layout NCHW (PyTorch default) vs NHWC (channels_last)",
    "E5_linear_width": "E5  Linear d → 4d on ViT tokens: only the width d changes",
    "E6_attention": "E6  Attention, same shapes: fused (SDPA) vs PyTorch math reference vs written out (manual)",
    "E8_memory_ops": "E8  Memory-bound ops on the same tensor",
    "E9_fusion": "E9  ResNet conv → BN → ReLU: separate vs BN folded into the conv weights",
}


def experiment_figs(exps, out, kern=None):
    main = main_kernels(kern) if kern is not None and len(kern) else {}
    for name, e in exps.groupby("experiment", sort=False):
        e = e[e.us_call.notna()]
        if e.empty:
            continue
        if name == "E7_batch":
            fig, ax = plt.subplots(figsize=(9, 5.5))
            series = {"vitB_fc1": ("GEMM (ViT-B fc1)", "#2a78d6", "-"), "vitB_attention": ("attention (ViT-B)", "#1baf7a", "-"),
                      "vitB_gelu": ("GELU, cold cache", "#6250d6", "--"), "vitB_gelu_warm": ("GELU, warm cache", "#6250d6", ":")}
            for key, (label, color, ls) in series.items():
                s = e[e.case.str.startswith(key + "_b")] if key != "vitB_gelu" else e[e.case.str.endswith("_cold")]
                if key == "vitB_gelu_warm":
                    s = e[e.case.str.endswith("_warm")]
                s = s.sort_values("images_per_call")
                y = s.mJ_per_img if "mJ_per_img" in s and s.mJ_per_img.notna().any() else s.us_per_img
                ax.plot(s.images_per_call, y, ls=ls, marker="o", color=color, lw=2, label=label)
            ax.set_xscale("log", base=2)
            ax.set_yscale("log")
            bs = sorted(e.images_per_call.unique())
            ax.set_xticks(bs, [str(int(b)) for b in bs])
            ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
            ax.yaxis.set_minor_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
            ax.set_xlabel("Batch size")
            ax.set_ylabel("Energy per image (mJ)" if "mJ_per_img" in e and e.mJ_per_img.notna().any() else "Time per image (µs)")
            ax.legend(frameon=False)
            ax.set_title("E7  Batch size: energy per image of one GEMM, one attention and one GELU (ViT-B shapes)")
        elif name in ("E1_conv_groups", "E2_kernel_size", "E3_pointwise_width", "E5_linear_width"):
            # everything relative to the first case, so FLOPs, time and energy share one axis
            fig, ax = plt.subplots(figsize=(10, 5.5))
            base = e.iloc[0]
            xs = range(len(e))
            ax.plot(xs, e.gflops / base.gflops, "-o", color="#8a8984", lw=2, label="FLOPs (maths to do)")
            ax.plot(xs, e.us_call / base.us_call, "-o", color="#2a78d6", lw=2, label="time")
            if "J_call" in e and e.J_call.notna().any():
                ax.plot(xs, e.J_call / base.J_call, "-o", color="#e34948", lw=2.4, label="energy")
            ax.set_yscale("log")
            ax.set_xticks(list(xs), e.case, rotation=30, ha="right")
            ax.set_ylabel(f"Relative to {base.case} (×)")
            ax.legend(frameon=False)
            for i, (_, r) in enumerate(e.iterrows()):
                ax.annotate(f"{r.flop_per_byte_ideal:.1f}", (i, r.gflops / base.gflops), xytext=(0, 7),
                            textcoords="offset points", ha="center", fontsize=8, color="#5f5e5a")
            ax.set_title(f"{EXP_TITLE.get(name, name)}\nFLOPs, time and energy relative to the first case (grey labels = FLOPs per byte)")
        else:
            fig, ax = plt.subplots(figsize=(10, 0.45 * len(e) + 1.5))
            use_j = "mJ_per_img" in e and e.mJ_per_img.notna().any()
            vals = e.mJ_per_img if use_j else e.us_per_img
            ax.barh(range(len(e)), vals, color="#2a78d6", height=0.65)
            for i, (_, r) in enumerate(e.iterrows()):
                ax.text(vals.iloc[i], i, f"  {vals.iloc[i]:.3g}  · {r.n_kernels} kernel(s), main: {main.get(r.id, '')}",
                        va="center", fontsize=8.5)
            ax.set_yticks(range(len(e)), e.case)
            ax.invert_yaxis()
            ax.grid(axis="y", visible=False)
            ax.set_xlabel("Energy per image (mJ)" if use_j else "Time per image (µs)")
            ax.set_xlim(0, vals.max() * 2.2)
            ax.set_title(EXP_TITLE.get(name, name))
        fig.savefig(os.path.join(out, f"exp_{name}.png"))
        plt.close(fig)


def top_ops(ops, out):
    cols = ["model", "id", "share_pct", "mJ_per_img_model", "count_per_forward", "role", "aten_op", "conv_type",
            "code_timm", "kernels", "libraries", "us_call", "power_W", "TFLOPs", "flop_per_byte_ideal", "bound"]
    t = ops.sort_values("share_pct", ascending=False).groupby("model").head(10)
    t[[c for c in cols if c in t]].to_csv(os.path.join(out, "top_ops.csv"), index=False)


# =============================================================================
# The presentation: story/ figures, one per slide, in drill-down order
# =============================================================================
ACCURACY = {  # ImageNet top-1 at the image size we run, as reported by timm (results-imagenet.csv); NOT measured by us
    "resnet50.a1_in1k": 81.24, "convnext_tiny.in12k_ft_in1k": 84.45, "tf_efficientnetv2_s.in21k_ft_in1k": 84.33,
    "swin_tiny_patch4_window7_224.ms_in1k": 81.39, "vit_small_patch16_224.augreg_in21k_ft_in1k": 81.40,
    "vit_base_patch16_224.augreg_in1k": 79.15}
LIB_COLOR = {"cuBLAS": "#2a78d6", "cuDNN": "#eb6834", "PyTorch attention (CUTLASS)": "#1baf7a",
             "PyTorch native": "#6250d6", "driver copy (no kernel)": "#e34948", "Triton": "#8a8984"}
BOUND_COLOR = {"compute-bound, tensor cores": "#2a78d6", "compute-bound, FP32 units only": "#9ec5f0",
               "memory-bound": "#6250d6", "latency-bound": "#eda100", "driver copy (Nsight cannot measure)": "#e34948"}


def lib_of(kernel, chain):
    """Library from the PyTorch call that launched the kernel, then from its name (same rule as opbench_vision.py)."""
    n, c = str(kernel).lower(), str(chain).lower()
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


ELEMENTWISE_OP = {"MulFunctor": "mul", "CUDAFunctor_add": "add", "FillFunctor": "fill", "launch_clamp_scalar": "ReLU",
                  "GeluCUDAKernelImpl": "GELU", "silu_kernel": "SiLU", "sigmoid_kernel_cuda": "sigmoid",
                  "direct_copy_kernel_cuda": "copy", "index_kernel": "index"}


def tidy(kernel):
    """Readable kernel name: no namespaces or template noise; for PyTorch's generic elementwise kernels, which op."""
    k = str(kernel).replace("(anonymous namespace)::", "")
    base = re.sub(r"^(void |at::native::|at::cuda::|cutlass::Kernel2<|cudnn::|cnn::)+", "", k)
    base = re.split(r"[<(]", base)[0] if not base.startswith("cutlass_") else base.split(">")[0]
    if "elementwise" in base:
        op = next((v for key, v in ELEMENTWISE_OP.items() if key in k), None)
        base = f"{base} [{op}]" if op else base
    return base[:52]


def main_kernels(kern):
    k = kern[kern.us.notna()]
    col = "kernel_full" if "kernel_full" in k else "kernel"
    return {i: tidy(d.loc[d.us.idxmax(), col]) for i, d in k.groupby("id")}


def bench_at(folder, batch):
    paths = sorted(glob.glob(os.path.join(os.path.dirname(os.path.abspath(folder)), "bench_*", "bench.csv")))
    if not paths:
        sys.exit("FAILED: no bench_*/bench.csv next to the opbench folder (needed for slides 1-3)")
    b = pd.read_csv(paths[-1])
    b = b[(b.status == "ok") & (b.batch_size == batch)].groupby("model")[["J_per_img", "avg_power_W", "img_per_s"]].mean()
    return b, paths[-1]


def bars(ax, models, values, color, fmt, xlabel):
    ax.barh(range(len(models)), values, color=color, height=0.65)
    for i, v in enumerate(values):
        ax.text(v, i, "  " + fmt(v), va="center", fontsize=9.5)
    ax.set_yticks(range(len(models)), [MODELS[m] for m in models])
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, max(values) * 1.3)
    ax.set_xlabel(xlabel)


def stacked(ax, table, order, colors, xlabel, unit="mJ"):
    left = np.zeros(len(order))
    for col in [c for c in colors if c in table.columns and table[c].sum() > 0]:
        v = table.reindex(order)[col].fillna(0).values
        ax.barh(range(len(order)), v, left=left, color=colors[col], edgecolor="white", height=0.7, label=col)
        left += v
    for i, tot in enumerate(left):
        ax.text(tot, i, f"  {tot:.0f} {unit}", va="center", fontsize=9.5)
    ax.set_yticks(range(len(order)), [MODELS[m] for m in order])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(xlabel)
    ax.legend(ncol=3, fontsize=9, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.16))


def op_efficiency(ops):
    """How close each op gets to the hardware limit that applies to it (measured bytes, measured time)."""
    d = ops.copy()
    ai = d.gflops * 1e3 / d.dram_MB
    roof = np.minimum(PEAK_TF32, ai * BW)                       # TFLOP/s the H100 could reach at this FLOPs per byte
    gbps = d.dram_MB / d.us_call * 1e3                          # measured DRAM GB/s
    d["efficiency_pct"] = np.where(d.gflops > 0, 100 * d.TFLOPs / roof, 100 * gbps / (BW * 1000))
    d["efficiency_basis"] = np.where(d.gflops > 0, "TFLOP/s vs roofline", "GB/s vs 2.4 TB/s")
    return d


def story(ops, exps, kern, folder, out):
    os.makedirs(out, exist_ok=True)
    batch = int(ops.batch.iloc[0])
    models = [m for m in MODELS if m in set(ops.model)]
    b, bench_file = bench_at(folder, batch)
    order = sorted(models, key=lambda m: b.J_per_img.get(m, 0))[::-1]        # most expensive on top... drawn bottom-up
    order = order[::-1]

    # 01 energy per model
    fig, ax = plt.subplots(figsize=(10, 4.2))
    e = [b.J_per_img[m] for m in order]
    bars(ax, order, e, "#e34948", lambda v: f"{v:.3f} J", f"Energy per image (J), whole model, batch {batch}")
    for i, m in enumerate(order):
        ax.text(max(e) * 1.3, i, f"top-1 {ACCURACY.get(m, float('nan')):.1f}%", va="center", ha="right", fontsize=9.5, color="#5f5e5a")
    ax.set_title(f"1  Energy per image (FP32, batch {batch})  ·  accuracy: ImageNet top-1 reported by timm")
    fig.savefig(os.path.join(out, "01_energy_per_model.png"))
    plt.close(fig)

    # 02 power and time
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 4.2), sharey=True)
    bars(a1, order, [b.avg_power_W[m] for m in order], "#eda100", lambda v: f"{v:.0f} W", "Average GPU power (W)")
    bars(a2, order, [1e6 / b.img_per_s[m] for m in order], "#2a78d6", lambda v: f"{v:.0f} µs", "GPU time per image (µs)")
    a2.tick_params(labelleft=False)
    fig.suptitle("2  Energy = power × time. Power is nearly the same for every model, so the energy ranking is the time ranking",
                 x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "02_power_and_time.png"))
    plt.close(fig)

    # 03 closure
    clo = ops.groupby("model").mJ_per_img_model.sum() / 1000
    fig, ax = plt.subplots(figsize=(10, 4.6))
    y = np.arange(len(order))
    ax.barh(y + 0.18, [b.J_per_img[m] for m in order], height=0.34, color="#8a8984", label="whole model (energy run)")
    ax.barh(y - 0.18, [clo[m] for m in order], height=0.34, color="#e34948", label="sum of all ops, each measured alone")
    for i, m in enumerate(order):
        ax.text(max(clo[m], b.J_per_img[m]), i, f"  {100 * (clo[m] / b.J_per_img[m] - 1):+.0f}%", va="center", fontsize=9.5)
    ax.set_yticks(y, [MODELS[m] for m in order])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Energy per image (J)")
    ax.legend(frameon=False, loc="lower right")
    ax.set_title("3  Splitting the model into ops keeps the energy: the sum of the ops matches the whole model")
    fig.savefig(os.path.join(out, "03_closure.png"))
    plt.close(fig)

    # 04 energy by layer
    o = ops.copy()
    o["group"] = o.role.str.split(";").str[0].map(ROLE_TO_GROUP).fillna("Other")
    t = o.pivot_table(index="model", columns="group", values="mJ_per_img_model", aggfunc="sum").fillna(0)
    fig, ax = plt.subplots(figsize=(12, 5))
    stacked(ax, t, order, GROUP_COLOR, f"Energy per image (mJ), batch {batch}")
    ax.set_title("4  Which layers use the energy")
    fig.savefig(os.path.join(out, "04_energy_by_layer.png"))
    plt.close(fig)

    # 05 energy by what limits it
    def limit(r):
        if not isinstance(r.bound, str) or not r.bound:
            return "driver copy (Nsight cannot measure)"
        if r.bound == "compute-bound":
            return "compute-bound, tensor cores" if r.tensor_pct >= 10 else "compute-bound, FP32 units only"
        return r.bound
    o["limit"] = o.apply(limit, axis=1)
    t = o.pivot_table(index="model", columns="limit", values="mJ_per_img_model", aggfunc="sum").fillna(0)
    fig, ax = plt.subplots(figsize=(12, 5))
    stacked(ax, t, order, BOUND_COLOR, f"Energy per image (mJ), batch {batch}")
    ax.set_title("5  What limits each op (Nsight Compute: ≥ 60% busy = bound)  ·  tensor cores = ≥ 10% tensor-pipe use")
    fig.savefig(os.path.join(out, "05_energy_by_bound.png"))
    plt.close(fig)

    # 06 roofline
    roofline(ops, kern, out)
    shutil.move(os.path.join(out, "roofline_ops.png"), os.path.join(out, "06_roofline.png"))

    # 07 library: energy, and how close its ops get to the hardware limit
    k = kern[kern.id.isin(ops.id)].copy()
    k["lib"] = [lib_of(n, c) for n, c in zip(k.kernel, k.chain)]
    k["us"] = k.us.fillna(0)
    k = k.merge(ops[["id", "model", "mJ_per_img_model"]], on="id")
    k["mJ"] = k.mJ_per_img_model * k.us / k.groupby("id").us.transform("sum")
    t = k.pivot_table(index="model", columns="lib", values="mJ", aggfunc="sum").fillna(0)
    dom = k.loc[k.groupby("id").us.idxmax(), ["id", "lib"]].set_index("id").lib
    eff = op_efficiency(ops[ops.dram_MB.notna()])
    eff["lib"] = eff.id.map(dom)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(17, 5.4), gridspec_kw={"width_ratios": [1.5, 1]})
    stacked(a1, t, order, LIB_COLOR, f"Energy per image (mJ), batch {batch}")
    a1.set_title("Energy by the library that ran the kernel\n(an op's energy split over its kernels by kernel time)", fontsize=10.5)
    rows = []
    for lib, g in eff.groupby("lib"):
        w = g.mJ_per_img_model
        n_m = int((g.efficiency_basis == "TFLOP/s vs roofline").sum())
        basis = ", ".join(x for x in [f"{n_m} maths ops" if n_m else "", f"{len(g) - n_m} data-movement ops" if len(g) - n_m else ""] if x)
        rows.append((lib, (g.efficiency_pct * w).sum() / w.sum(), w.sum(), len(g), basis))
    rows = sorted(rows, key=lambda r: r[1])
    a2.barh(range(len(rows)), [r[1] for r in rows], color=[LIB_COLOR.get(r[0], "#8a8984") for r in rows], height=0.6)
    for i, r in enumerate(rows):
        a2.text(r[1] + 2, i, f"{r[1]:.0f}%  ({r[4]}, {r[2]:.0f} mJ)", va="center", fontsize=8.5,
                bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
    a2.set_yticks(range(len(rows)), [r[0] for r in rows])
    a2.set_xlim(0, 190)
    a2.axvline(100, color="#3d3d3a", lw=1)
    a2.grid(axis="y", visible=False)
    a2.set_xlabel("% of the hardware limit reached (energy-weighted over its ops)")
    a2.set_title("How close each library gets to the H100's limit\n(maths ops: TFLOP/s vs roofline; data-movement ops: GB/s vs 2.4 TB/s)",
                 fontsize=10.5)
    fig.suptitle("7  Who ran the work, and how well", x=0.01, ha="left", fontsize=12.5)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "07_energy_by_library.png"))
    plt.close(fig)

    # 08 top ops per model, as a slide table
    mk = main_kernels(kern)
    eff = eff.set_index("id")
    for m in models:
        top = ops[ops.model == m].nlargest(8, "share_pct")
        cells = []
        for i, (_, r) in enumerate(top.iterrows(), 1):
            code = str(r.code_timm).split(" || ")[0].replace("timm/models/", "").replace("timm/layers/", "layers/")
            code = re.sub(r" \w+\(\): ", "  ", code)
            what = r.conv_type if isinstance(r.get("conv_type"), str) else r.aten_op.split(".")[1]
            dom_lib = dom.get(r.id, "")
            e_pct = eff.efficiency_pct.get(r.id, float("nan"))
            cells.append([str(i), f"{r.share_pct:.1f}%", f"{r.mJ_per_img_model:.1f}", f"x{r.count_per_forward}",
                          code[:58], what, mk.get(r.id, ""), dom_lib, limit(r),
                          "" if r.tensor_pct != r.tensor_pct else f"{r.tensor_pct:.0f}%",
                          "" if e_pct != e_pct else f"{e_pct:.0f}%"])
        cols = ["#", "share", "mJ/img", "calls", "timm code line", "op", "main kernel", "library", "limited by",
                "tensor cores", "% of HW limit"]
        fig, ax = plt.subplots(figsize=(22, 0.34 * len(cells) + 0.6))
        ax.axis("off")
        tb = ax.table(cellText=cells, colLabels=cols, loc="center", cellLoc="left", colLoc="left",
                      colWidths=[0.02, 0.045, 0.045, 0.035, 0.23, 0.07, 0.215, 0.11, 0.15, 0.05, 0.06])
        tb.auto_set_font_size(False)
        tb.set_fontsize(9)
        tb.scale(1, 1.45)
        for (row, col), cell in tb.get_celld().items():
            cell.set_edgecolor("#e6e5e0")
            if row == 0:
                cell.set_text_props(fontweight="bold")
        total = ops[ops.model == m].mJ_per_img_model.sum()
        ax.set_title(f"8  {MODELS[m]}: the {len(cells)} costliest ops, {top.share_pct.sum():.0f}% of its {total:.0f} mJ per image",
                     fontsize=12)
        fig.savefig(os.path.join(out, f"08_top_ops_{m.split('.')[0]}.png"))
        plt.close(fig)

    # 09-16 the code that ran, line by line, with its measured numbers (plot_code.py)
    from plot_code import make_cards
    nxt = make_cards(folder, out, first=9)

    # 17+ experiments, numbered in order
    tmp = os.path.join(out, "_exp")
    os.makedirs(tmp, exist_ok=True)
    experiment_figs(exps, tmp, kern)
    for i, name in enumerate(dict.fromkeys(exps.experiment), nxt):
        src = os.path.join(tmp, f"exp_{name}.png")
        if os.path.exists(src):
            shutil.move(src, os.path.join(out, f"{i:02d}_{name}.png"))
    shutil.rmtree(tmp)
    print(f"story figures in {out} (bench data: {bench_file})")


def main():
    folder = sys.argv[1]
    out = os.path.join(folder, "plots")
    os.makedirs(out, exist_ok=True)
    ops, exps, kern = load(folder)
    problems = []
    if not len(ops) or "J_call" not in ops or ops.J_call.isna().any():
        problems.append("ops.csv missing or some ops have no measured energy")
    if not len(exps) or "J_call" not in exps or exps.J_call.isna().any():
        problems.append("experiments.csv missing or some cases have no measured energy")
    if "dram_MB" not in ops:
        problems.append("ncu_ops.csv missing")
    else:
        drv = kern[kern.kernel.str.startswith(("Memcpy", "Memset"))]
        copy_only = set(kern.id) - set(kern[~kern.index.isin(drv.index)].id)    # only driver copies: Nsight cannot measure
        lacking = ops[ops.dram_MB.isna() & ~ops.id.isin(copy_only)]
        if len(lacking):
            problems.append(f"{len(lacking)} ops have no measured DRAM bytes: {list(lacking.id)[:10]}")
    if problems:
        sys.exit("FAILED: no plots, measured data incomplete:\n  " + "\n  ".join(problems))
    if len(ops):
        energy_by_kind(ops, kern, out)
        roofline(ops, kern, out)
        top_ops(ops, out)
    if len(exps):
        experiment_figs(exps, out, kern)
    story(ops, exps, kern, folder, os.path.join(out, "story"))
    c = os.path.join(folder, "closure.csv")
    if os.path.exists(c):
        print(pd.read_csv(c)[["model", "sum_ops_J_per_img", "bench_J_per_img", "ratio_J", "ratio_time"]].round(3).to_string(index=False))
    print(f"saved plots in {out}")


if __name__ == "__main__":
    main()
