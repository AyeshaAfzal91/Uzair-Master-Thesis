"""Evidence figures that explain the batch-size results by combining all three runs.

  kernel_time_per_image.png   GPU time per image of each kernel type vs batch (profile run).
                              Shows WHY the shares in kernel_types_by_batch.png move: maths kernels get
                              much cheaper per image, memory kernels hardly do.
  ncu_bs1_to_bs256.png        How busy each kernel type keeps memory and compute, batch 1 -> 256 (Nsight).
                              Shows which kernels become memory-bound and which compute-bound.
  efficientnet_energy_bump.png  Energy, power, kernel time and L2 cache of EfficientNetV2-S on one axis:
                              the reason for its energy bump at batch 16-32.
  roofline_measured_bs256.png Roofline per layer type at batch 256: FLOPs counted by PyTorch, bytes
                              measured by Nsight, time from the profiler.

Run after plot_ncu.py (it needs ncu_<N>/plots/ncu_kernels_with_layers.csv):
  python plot_evidence.py <bench_dir> <profile_dir> <ncu_dir>
Saves into <results>/evidence/ (next to the three run folders).
"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FixedLocator, NullLocator, ScalarFormatter  # noqa: E402
from plot_profile import MODELS, KIND_COLOR, MODEL_COLOR  # noqa: E402  same names and colours as the profile plots

SHOW = [m for m in MODELS if "augreg2" not in m]        # ViT-B IN-21k = same network as IN-1k
MATHS = ["matmul (GEMM)", "convolution", "attention (fused)"]
MEMORY = ["elementwise", "norm", "copy / layout", "softmax", "reduction / pool"]
EFFNET = "tf_efficientnetv2_s.in21k_ft_in1k"

def time_per_image(prof, out):
    k = pd.read_csv(os.path.join(prof, "kernels.csv"))
    t = k.groupby(["model", "batch_size", "kind"]).gpu_us.sum().reset_index()
    t["us_img"] = t.gpu_us / t.batch_size
    t["share"] = 100 * t.gpu_us / t.groupby(["model", "batch_size"]).gpu_us.transform("sum")
    fig, axes = plt.subplots(2, 3, figsize=(16, 12))
    for ax, m in zip(axes.flat, SHOW):
        d = t[t.model == m]
        keep = d.groupby("kind").share.max()
        for kind in MATHS + MEMORY:
            if keep.get(kind, 0) < 2:          # skip kinds that never reach 2 % of the time
                continue
            s = d[d.kind == kind].set_index("batch_size").us_img
            f = s.iloc[0] / s.loc[256]
            ax.plot(s.index, s, "-" if kind in MATHS else "--", marker="o" if kind in MATHS else "s", ms=4.5,
                    lw=2.4 if kind in MATHS else 2, color=KIND_COLOR[kind], label=f"{kind}   {f:.1f}× cheaper")
        ax.set_xscale("log", base=2); ax.set_yscale("log")
        xs = [x for x in [1, 4, 16, 64, 256, 1024, 4096, 16384] if x <= d.batch_size.max()]
        ax.xaxis.set_major_locator(FixedLocator(xs)); ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.xaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_major_locator(FixedLocator([1, 2, 5, 10, 20, 50, 100, 200, 500, 1000]))
        ax.yaxis.set_major_formatter(ScalarFormatter()); ax.yaxis.set_minor_locator(NullLocator())
        ax.axvline(256, color="#c9c8c2", lw=1, zorder=0)
        ax.set_title(MODELS[m]); ax.set_xlabel("Batch size"); ax.set_ylabel("GPU time per image (µs, log)")
        ax.legend(fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=False, columnspacing=1.2)
    fig.suptitle("Time per image for each kernel type  ·  solid = maths kernels, dashed = memory kernels  ·  "
                 "legend: how much cheaper per image from batch 1 to 256", x=0.01, ha="left", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.96), h_pad=3)
    fig.savefig(os.path.join(out, "kernel_time_per_image.png"))
    plt.close(fig)


def wavg(d, c):
    d = d[d[c].notna()]
    return np.average(d[c], weights=d.time_us) if len(d) else np.nan


def ncu_movement(n, out):
    rows = []
    for (m, bs, kind), d in n[n.batch_size.isin([1, 256])].groupby(["model", "batch_size", "kind"]):
        rows.append(dict(model=m, bs=bs, kind=kind, sm=wavg(d, "sm_busy_pct"), dram=wavg(d, "dram_busy_pct"),
                         t=d.time_us.sum()))
    r = pd.DataFrame(rows)
    r["share"] = 100 * r.t / r.groupby(["model", "bs"]).t.transform("sum")
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    for ax, m in zip(axes.flat, SHOW):
        d = r[r.model == m]
        ax.axvspan(60, 100, color="#efeef9", zorder=0); ax.axhspan(60, 100, color="#e9f1fb", zorder=0)
        ax.text(62, 97, "memory-bound zone →", va="top", fontsize=8.5, color="#6250d6")
        ax.text(3, 97, "↑ compute-bound zone", va="top", fontsize=8.5, color="#2a78d6")
        for kind in MATHS + MEMORY:
            a, b = d[(d.kind == kind) & (d.bs == 1)], d[(d.kind == kind) & (d.bs == 256)]
            if a.empty or b.empty or b.share.iloc[0] < 2:
                continue
            x0, y0, x1, y1 = a.dram.iloc[0], a.sm.iloc[0], b.dram.iloc[0], b.sm.iloc[0]
            c = KIND_COLOR[kind]
            ax.plot(x0, y0, "o", mfc="white", mec=c, mew=2, ms=7)
            ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=c, lw=2, shrinkA=4, shrinkB=2))
            ax.plot(x1, y1, "o", color=c, ms=8)
            ax.annotate(f"{kind.split(' (')[0]}", (x1, y1), xytext=(5, 4), textcoords="offset points", fontsize=8.5, color="#3d3d3a")
        ax.set_xlim(0, 100); ax.set_ylim(0, 100)
        ax.set_xlabel("Memory busy (% of peak DRAM throughput)"); ax.set_ylabel("Compute busy (% of peak SM throughput)")
        ax.set_title(MODELS[m])
    fig.suptitle("Where each kernel type moves from batch 1 (hollow) to batch 256 (filled)  ·  measured with Nsight Compute  ·  "
                 "≥ 60 % = bound by that resource", x=0.01, ha="left", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(os.path.join(out, "ncu_bs1_to_bs256.png"))
    plt.close(fig)


def efficientnet_bump(bench, prof, n, out):
    b = pd.read_csv(os.path.join(bench, "bench.csv"))
    b = b[(b.status == "ok") & (b.model == EFFNET)].groupby("batch_size")[["J_per_img", "avg_power_W", "img_per_s", "sm_clock_MHz"]].mean()
    b = b[b.index <= 512]
    k = pd.read_csv(os.path.join(prof, "kernels.csv"))
    k = k[(k.model == EFFNET) & (k.batch_size <= 512)]
    k["grp"] = np.where(k.kind.isin(["convolution", "matmul (GEMM)"]), "conv", "mem")
    t = k.pivot_table(index="batch_size", columns="grp", values="gpu_us", aggfunc="sum")
    t = t.div(t.index, axis=0)
    n = n[(n.model == EFFNET) & n.kind.isin(["norm", "elementwise"])]
    c = {bs: (np.average(d.l2_hit_pct.dropna(), weights=d.time_us[d.l2_hit_pct.notna()]), d.dram_MB.sum() / bs)
         for bs, d in n.groupby("batch_size")}

    xs = list(b.index)
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.6), sharex=True)
    (a1, a2), (a3, a4) = axes
    for ax in axes.flat:
        ax.axvspan(8, 32, color="#fbe9d8", zorder=0)
    a1.plot(b.index, b.J_per_img, "-o", color="#1baf7a", lw=2.2)
    best = b.J_per_img.idxmin()
    a1.annotate(f"lowest: {b.J_per_img[best]:.3f} J at batch {best}", (best, b.J_per_img[best]), xytext=(0, -26),
                textcoords="offset points", ha="center", fontsize=9.5)
    a1.annotate(f"bump: {b.J_per_img[32]:.3f} J at batch 32 (+{100 * (b.J_per_img[32] / b.J_per_img[best] - 1):.0f}%)",
                (32, b.J_per_img[32]), xytext=(10, 10), textcoords="offset points", fontsize=9.5)
    a1.set_ylabel("Energy per image (J)")
    a1.set_title("① Energy per image (energy run)")
    a1.set_ylim(0.28, 0.5)

    a2.plot(b.index, b.avg_power_W, "-o", color="#e34948", lw=2.2)
    a2.axhline(500, color="#9a9a96", ls="--", lw=1.3)
    a2.text(512, 503, "power limit 500 W", ha="right", va="bottom", fontsize=9, color="#5f5e5a")
    for bs in (8, 32):
        a2.annotate(f"{b.avg_power_W[bs]:.0f} W, {b.img_per_s[bs]:.0f} img/s", (bs, b.avg_power_W[bs]), xytext=(6, -16),
                    textcoords="offset points", fontsize=9)
    a2.set_ylabel("GPU power (W)")
    a2.set_ylim(200, 540)
    a2.set_title("② Power keeps rising until the limit, speed does not (energy run)")

    a3.plot(t.index, t["mem"], "-o", color="#6250d6", lw=2.2, label="norm, SiLU, copies, pooling (memory-bound)")
    a3.plot(t.index, t["conv"], "-s", color="#2a78d6", lw=2.2, label="convolutions + matrix multiplies")
    a3.annotate(f"{t['mem'][8]:.0f} → {t['mem'][32]:.0f} µs: gets slower", (32, t["mem"][32]), xytext=(8, 8),
                textcoords="offset points", fontsize=9, color="#6250d6")
    a3.set_ylabel("GPU time per image (µs)")
    a3.set_ylim(0, 1050)
    a3.legend(fontsize=9, loc="upper right", frameon=False)
    a3.set_title("③ Time per image by kernel group (profile run)")

    cb = sorted(c)
    a4.plot(cb, [c[x][0] for x in cb], "-o", color="#eb6834", lw=2.2)
    for x in cb:
        a4.annotate(f"{c[x][1]:.0f} MB/img", (x, c[x][0]), xytext=(4, 7), textcoords="offset points", fontsize=8.5, color="#5f5e5a")
    a4.set_ylabel("L2 cache hit rate (%)")
    a4.set_ylim(40, 100)
    a4.set_title("④ Norm + SiLU: cache hits fall, main-memory traffic rises (Nsight Compute)")

    for ax in axes[1]:
        ax.set_xscale("log", base=2)
        ax.xaxis.set_major_locator(FixedLocator(xs))
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xlabel("Batch size")
    fig.suptitle("Why EfficientNetV2-S has an energy bump at batch 16–32  ·  shaded = batch 8–32", x=0.01, ha="left", fontsize=13.5)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "efficientnet_energy_bump.png"))
    plt.close(fig)


def roofline_measured(prof, n, out):
    """Roofline at batch 256: FLOPs from FlopCounterMode, bytes measured by Nsight, time from the profiler."""
    PEAK_TF32, PEAK_FP32, BW = 535.3, 66.9, 2.396   # TFLOP/s, TFLOP/s, TB/s (132 SMs at 1980 MHz)
    SHORT = {"conv_1x1": "1×1 conv", "conv_kxk": "3×3 conv", "conv_depthwise": "depthwise", "mlp.fc1": "fc1",
             "mlp.fc2": "fc2", "attention.qkv": "qkv", "attention.proj": "proj", "attention.core": "attn core",
             "squeeze_excite": "SE", "patch_embed": "patch embed", "linear": "linear", "linear_all": "Linear layers"}
    NAME = {"resnet50.a1_in1k": "RN50", "convnext_tiny.in12k_ft_in1k": "CNX", "tf_efficientnetv2_s.in21k_ft_in1k": "ENv2",
            "swin_tiny_patch4_window7_224.ms_in1k": "Swin", "vit_small_patch16_224.augreg_in21k_ft_in1k": "ViT-S",
            "vit_base_patch16_224.augreg_in1k": "ViT-B"}
    r = pd.read_csv(os.path.join(prof, "roles.csv"))
    r = r[(r.batch_size == 256) & r.model.isin(NAME) & (r.gflops > 1) & r.role.isin(SHORT)]
    SHORT["mlp.fc1"] = SHORT["linear_all"]
    n = n[n.batch_size == 256].groupby(["model", "role"]).agg(nk=("time_us", "size"), mb_meas=("dram_MB", "sum")).reset_index()
    r = r.merge(n, on=["model", "role"], how="left")
    r["measured"] = r.nk.notna() & (r.nk >= 0.45 * r.kernels)        # profile counts 2 iterations, Nsight 1 forward
    r["mb_used"] = np.where(r.measured, r.mb_meas, r.mb)
    LIN = ["attention.qkv", "attention.proj", "mlp.fc1", "mlp.fc2", "linear"]
    r["role"] = np.where(r.role.isin(LIN), "linear_all", r.role)          # one point per model for all Linear layers
    r = r.groupby(["model", "role"], as_index=False).agg(share_pct=("share_pct", "sum"), gflops=("gflops", "sum"),
            gpu_us=("gpu_us", "sum"), mb=("mb", "sum"), mb_meas=("mb_meas", "sum"), measured=("measured", "all"),
            mb_used=("mb_used", "sum"))
    r["tflops"] = r.gflops / r.gpu_us                                     # GFLOP / µs = PFLOP/s -> *1000 below
    r["tflops"] *= 1e3
    r["ai"] = r.gflops * 1e3 / r.mb_used


    OFFSET = {("CNX", "linear_all"): (-8, 4, "right"), ("Swin", "linear_all"): (-8, -10, "right"),
              ("RN50", "conv_1x1"): (-8, -10, "right"), ("ENv2", "conv_1x1"): (-8, 4, "right"),
              ("ViT-S", "attention.core"): (9, 3, "left"), ("ViT-B", "attention.core"): (9, -11, "left")}
    fig, ax = plt.subplots(figsize=(13, 8.5))
    x = np.logspace(-1.5, 3.2, 300)
    ax.plot(x, np.minimum(PEAK_TF32, BW * x), color="#3d3d3a", lw=2)
    ax.plot(x, np.minimum(PEAK_FP32, BW * x), color="#9a9a96", lw=1.5, ls="--")
    ax.text(900, PEAK_TF32 * 1.12, "tensor-core (TF32) peak 535 TFLOP/s", ha="right", va="bottom", fontsize=10)
    ax.text(900, PEAK_FP32 * 1.08, "FP32-unit peak 67 TFLOP/s", ha="right", fontsize=10, color="#5f5e5a")
    ax.text(0.25, BW * 0.25 * 0.45, "memory roof 2.4 TB/s", rotation=31, fontsize=10, color="#3d3d3a")
    for ridge, lab in [(PEAK_TF32 / BW, "ridge 223"), (PEAK_FP32 / BW, "ridge 28")]:
        ax.axvline(ridge, color="#d3d1c7", lw=1, zorder=0)
        ax.text(ridge * 1.05, 0.065, lab, fontsize=9, color="#5f5e5a")
    for _, p in r.iterrows():
        c = MODEL_COLOR[p.model]
        ax.scatter(p.ai, p.tflops, s=40 + 6 * p.share_pct, color=c if p.measured else "white", edgecolor=c, lw=2, zorder=3)
        dx, dy, ha = OFFSET.get((NAME[p.model], p.role), (6, -3, "left"))
        ax.annotate(f"{NAME[p.model]} {SHORT[p.role]}", (p.ai, p.tflops), xytext=(dx, dy), textcoords="offset points",
                    fontsize=8.5, ha=ha)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(0.03, 1000); ax.set_ylim(0.05, 900)
    ax.set_xlabel("Arithmetic intensity (FLOPs per byte of main memory traffic)")
    ax.set_ylabel("Achieved performance (TFLOP/s)")
    ax.text(0.035, 9, "elementwise, norm, copy, softmax:\n≈ 0–1 FLOP/byte, run at 1.3–2.2 TB/s\n(no matrix maths, so not drawn)",
            fontsize=9.5, color="#5f5e5a", va="center")
    h = [plt.Line2D([], [], marker="o", ls="", color=MODEL_COLOR[m], ms=8) for m in NAME]
    h += [plt.Line2D([], [], marker="o", ls="", mfc="#7a7974", mec="#7a7974", ms=8),
          plt.Line2D([], [], marker="o", ls="", mfc="white", mec="#7a7974", mew=2, ms=8)]
    ax.legend(h, [MODELS[m] for m in NAME] + ["bytes measured (Nsight)", "bytes estimated (Nsight missed kernels)"],
              loc="upper left", bbox_to_anchor=(0, 0.93), fontsize=9.5, frameon=False)
    ax.set_title("Roofline at batch 256  ·  FLOPs counted by PyTorch, bytes measured by Nsight Compute, time from the profiler  ·  "
                 "dot size = share of model time", fontsize=11.5)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "roofline_measured_bs256.png"), dpi=200)
    plt.close(fig)
    r.to_csv(os.path.join(out, "roofline_points_bs256.csv"), index=False)


def main():
    bench, prof, ncu = sys.argv[1:4]
    out = os.path.join(os.path.dirname(os.path.abspath(bench)), "evidence")
    os.makedirs(out, exist_ok=True)
    n = pd.read_csv(os.path.join(ncu, "plots", "ncu_kernels_with_layers.csv"))
    time_per_image(prof, out)
    ncu_movement(n, out)
    efficientnet_bump(bench, prof, n, out)
    roofline_measured(prof, n, out)
    print(f"saved kernel_time_per_image.png, ncu_bs1_to_bs256.png, efficientnet_energy_bump.png, "
          f"roofline_measured_bs256.png (+ roofline_points_bs256.csv) in {out}")


if __name__ == "__main__":
    main()
