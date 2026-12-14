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

Run:  python plot_opbench.py ../results/v2.2_results/opbench_<jobid>
"""
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402

from plot_profile import KIND_COLOR, KINDS, MODELS  # noqa: E402  same names and colours as the other plots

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
            df[["dram_MB", "bound", "tensor_pct", "l2_hit_pct"]] = df[["id"]].merge(
                ncu[["id", "dram_MB", "bound", "tensor_pct", "l2_hit_pct"]], on="id", how="left")[["dram_MB", "bound", "tensor_pct", "l2_hit_pct"]].values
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


def experiment_figs(exps, out):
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
            ax.set_title(f"{name}: FLOPs vs time vs energy (grey labels = FLOPs per byte)")
        else:
            fig, ax = plt.subplots(figsize=(10, 0.45 * len(e) + 1.5))
            use_j = "mJ_per_img" in e and e.mJ_per_img.notna().any()
            vals = e.mJ_per_img if use_j else e.us_per_img
            ax.barh(range(len(e)), vals, color="#2a78d6", height=0.65)
            for i, (_, r) in enumerate(e.iterrows()):
                ax.text(vals.iloc[i], i, f"  {vals.iloc[i]:.3g}  · {r.n_kernels} kernel(s): {str(r.kernels)[:60]}",
                        va="center", fontsize=8.5)
            ax.set_yticks(range(len(e)), e.case)
            ax.invert_yaxis()
            ax.grid(axis="y", visible=False)
            ax.set_xlabel("Energy per image (mJ)" if use_j else "Time per image (µs)")
            ax.set_xlim(0, vals.max() * 2.2)
            ax.set_title(name)
        fig.savefig(os.path.join(out, f"exp_{name}.png"))
        plt.close(fig)


def top_ops(ops, out):
    cols = ["model", "id", "share_pct", "mJ_per_img_model", "count_per_forward", "role", "aten_op", "conv_type",
            "code_timm", "kernels", "libraries", "us_call", "power_W", "TFLOPs", "flop_per_byte_ideal", "bound"]
    t = ops.sort_values("share_pct", ascending=False).groupby("model").head(10)
    t[[c for c in cols if c in t]].to_csv(os.path.join(out, "top_ops.csv"), index=False)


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
        experiment_figs(exps, out)
    c = os.path.join(folder, "closure.csv")
    if os.path.exists(c):
        print(pd.read_csv(c)[["model", "sum_ops_J_per_img", "bench_J_per_img", "ratio_J", "ratio_time"]].round(3).to_string(index=False))
    print(f"saved plots in {out}")


if __name__ == "__main__":
    main()
