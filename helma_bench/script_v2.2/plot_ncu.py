"""
Figures from ncu_vision.py results (no GPU needed).

  python plot_ncu.py ../results/v2.2_results/ncu_<jobid>  [../results/v2.2_results/profile_<jobid>]

The optional profile folder adds the comparison "our estimated bytes vs measured bytes".
Writes to ../results/v2.2_results/ncu_<jobid>/plots/:
  units_bs<B>.png          per kernel type: how busy the tensor cores and the normal FP32 units (FMA) were
  bound_measured.png       share of kernel time that is compute-, memory- or latency-bound, MEASURED
  dram_estimated_vs_measured.png   our byte estimate (profile) vs bytes really moved (ncu), per image
  cache_by_batch.png       models measured at 3+ batch sizes (EfficientNet): L2 hit rate and DRAM bytes
                           of the memory-bound kernels (norm, elementwise) vs batch size
  ncu_summary.csv          per model, batch and kernel type: time share and all measured metrics
Percentages are averaged over kernels weighted by kernel time.
"""
import os
import sys

import numpy as np
import pandas as pd

from plot_profile import KINDS, MODEL_COLOR, batch_axis, in_order, legend_right, name, plt, save

BOUND_COLOR = {"compute-bound": "#2a78d6", "memory-bound": "#eb6834", "latency-bound": "#b9b8b3"}
BUSY = 60  # same threshold as ncu_vision.py


def wmean(d, col):
    """Time-weighted mean of a percentage column (NaN if no kernel has it)."""
    ok = d[col].notna() if col in d else pd.Series(False, index=d.index)
    return np.average(d.loc[ok, col], weights=d.loc[ok, "time_us"]) if ok.any() and d.loc[ok, "time_us"].sum() > 0 else np.nan


def summary(df):
    rows = []
    for (m, bs, kind), d in df.groupby(["model", "batch_size", "kind"]):
        total = df[(df.model == m) & (df.batch_size == bs)].time_us.sum()
        rows.append({"model": m, "batch_size": bs, "kind": kind, "kernels": len(d),
                     "time_share_pct": 100 * d.time_us.sum() / total,
                     "dram_MB_per_img": d.dram_MB.sum() / bs,
                     "dram_GBps": (d.dram_read_B + d.dram_write_B).sum() / d.time_ns.sum(),
                     **{c: wmean(d, c) for c in ["l2_hit_pct", "sm_busy_pct", "dram_busy_pct", "tensor_pct",
                                                 "fma_pct", "occupancy_pct"]}})
    s = pd.DataFrame(rows)
    s["bound"] = "latency-bound"
    s.loc[(s.sm_busy_pct >= BUSY) & (s.sm_busy_pct >= s.dram_busy_pct), "bound"] = "compute-bound"
    s.loc[(s.dram_busy_pct >= BUSY) & (s.dram_busy_pct > s.sm_busy_pct), "bound"] = "memory-bound"
    s.loc[s.sm_busy_pct.isna() | s.dram_busy_pct.isna(), "bound"] = ""
    return s


def units(s, bs, out):
    """Per model: tensor-core vs FMA busy % for each kernel type (the 'which units does it use' question)."""
    d = s[s.batch_size == bs]
    models = in_order(d.model.unique())
    if not models or "tensor_pct" not in d or d.tensor_pct.isna().all():
        return
    cols = 3
    rows = int(np.ceil(len(models) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(17, 4.6 * rows), sharey=True, squeeze=False)
    for ax, m in zip(axes.flat, models):
        g = d[d.model == m].set_index("kind").reindex([k for k in KINDS if k in set(d[d.model == m].kind)])
        x = np.arange(len(g))
        ax.bar(x - 0.2, g.tensor_pct.fillna(0), 0.4, color="#2a78d6", label="tensor cores busy")
        ax.bar(x + 0.2, g.fma_pct.fillna(0), 0.4, color="#eda100", label="FP32 units (FMA) busy")
        for xi, share in zip(x, g.time_share_pct):
            ax.text(xi, 101, f"{share:.0f}%", ha="center", va="bottom", fontsize=8, color="#5f5e5a")
        ax.set_xticks(x, g.index, rotation=35, ha="right", fontsize=9)
        ax.set_ylim(0, 112)
        ax.grid(axis="x", visible=False)
        ax.set_title(name(m), fontsize=12)
    for ax in axes[:, 0]:
        ax.set_ylabel("% of peak (time-weighted)")
    for ax in axes.flat[len(models):]:
        ax.axis("off")
    fig.legend(*axes.flat[0].get_legend_handles_labels(), loc="upper right", ncol=2, frameon=False)
    fig.suptitle(f"Which units each kernel type keeps busy  ·  batch {bs}  ·  grey numbers = share of kernel time",
                 x=0.01, ha="left", fontsize=14)
    fig.tight_layout()
    save(fig, out, f"units_bs{bs}.png")


def bound_measured(df, out):
    """Share of kernel time per measured verdict, per model, batch 1 and 256."""
    d = df[df.bound != ""]
    batches = [b for b in (1, 256) if b in set(d.batch_size)]
    if not batches:
        return
    fig, axes = plt.subplots(1, len(batches), figsize=(7 * len(batches), 5), sharey=True, squeeze=False)
    for ax, bs in zip(axes[0], batches):
        g = d[d.batch_size == bs]
        models = in_order(g.model.unique())
        share = g.pivot_table(index="model", columns="bound", values="time_us", aggfunc="sum").reindex(models).fillna(0)
        share = share.div(share.sum(axis=1), axis=0) * 100
        bottom = np.zeros(len(share))
        for v in BOUND_COLOR:
            if v in share:
                ax.bar(range(len(share)), share[v], bottom=bottom, color=BOUND_COLOR[v], edgecolor="white", label=v)
                bottom += share[v].values
        ax.set_xticks(range(len(share)), [name(m) for m in share.index], rotation=30, ha="right")
        ax.set_ylim(0, 100)
        ax.grid(axis="x", visible=False)
        ax.set_title(f"Batch {bs}")
    axes[0, 0].set_ylabel("Share of kernel time (%)")
    legend_right(axes[0, -1])
    fig.suptitle(f"Measured bottleneck (ncu): a kernel is compute- or memory-bound if SMs or DRAM reach "
                 f"{BUSY}% of peak, otherwise latency-bound", x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    save(fig, out, "bound_measured.png")


def estimated_vs_measured(df, profile_dir, out):
    """Total bytes per image: profile_vision's estimate vs DRAM bytes measured by ncu."""
    path = os.path.join(profile_dir or "", "roles.csv")
    if not profile_dir or not os.path.exists(path):
        return
    est = pd.read_csv(path).groupby(["model", "batch_size"]).mb.sum().rename("estimated")
    meas = df.groupby(["model", "batch_size"]).dram_MB.sum().rename("measured")
    both = pd.concat([est, meas], axis=1).dropna().reset_index()
    both = both[both.batch_size.isin([1, 256])]
    if both.empty:
        return
    both["estimated"] /= both.batch_size
    both["measured"] /= both.batch_size
    fig, ax = plt.subplots(figsize=(11, 5))
    labels, x = [], 0
    for m in in_order(both.model.unique()):
        for bs in sorted(both[both.model == m].batch_size):
            r = both[(both.model == m) & (both.batch_size == bs)].iloc[0]
            ax.bar(x - 0.2, r.estimated, 0.4, color="#b9b8b3", label="estimated (profile)" if x == 0 else None)
            ax.bar(x + 0.2, r.measured, 0.4, color=MODEL_COLOR.get(m, "#7a7974"),
                   label="measured DRAM (ncu)" if x == 0 else None)
            labels.append(f"{name(m)}\nbs {bs}")
            x += 1
    ax.set_xticks(range(len(labels)), labels, fontsize=8, rotation=0)
    ax.set_ylabel("MB moved per image")
    ax.grid(axis="x", visible=False)
    ax.set_title("Memory traffic per image: our estimate vs measured  ·  measured below estimate = served by the L2 cache")
    legend_right(ax)
    save(fig, out, "dram_estimated_vs_measured.png")


def cache_by_batch(df, out):
    """For models measured at 3+ batch sizes: L2 hit rate and DRAM MB/img of norm + elementwise kernels."""
    kinds = ["norm", "elementwise"]
    models = [m for m in in_order(df.model.unique()) if df[df.model == m].batch_size.nunique() >= 3]
    if not models:
        return
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    for m in models:
        for kind, style in zip(kinds, ["-", "--"]):
            d = df[(df.model == m) & (df.kind == kind)]
            g = d.groupby("batch_size")
            hit = g.apply(lambda x: wmean(x, "l2_hit_pct"))
            mb = g.dram_MB.sum() / g.dram_MB.sum().index
            lab = f"{name(m)}: {kind}"
            axes[0].plot(hit.index, hit.values, style, marker="o", color=MODEL_COLOR.get(m), label=lab)
            axes[1].plot(mb.index, mb.values, style, marker="o", color=MODEL_COLOR.get(m), label=lab)
    for ax in axes:
        batch_axis(ax, sorted(df[df.model.isin(models)].batch_size.unique()))
    axes[0].set_ylabel("L2 cache hit rate (%)")
    axes[0].set_ylim(0, 100)
    axes[1].set_ylabel("DRAM traffic per image (MB)")
    axes[1].set_ylim(bottom=0)
    axes[0].set_title("Cache hits of the memory-bound kernels")
    axes[1].set_title("Main-memory traffic of the same kernels")
    legend_right(axes[1], fontsize=9)
    fig.tight_layout()
    save(fig, out, "cache_by_batch.png")


def main():
    path = sys.argv[1]
    profile_dir = sys.argv[2] if len(sys.argv) > 2 else None
    out = os.path.join(path, "plots")
    os.makedirs(out, exist_ok=True)
    df = pd.read_csv(os.path.join(path, "ncu_kernels.csv"))
    df["bound"] = df["bound"].fillna("") if "bound" in df else ""
    s = summary(df)
    s.to_csv(os.path.join(out, "ncu_summary.csv"), index=False)
    for bs in (1, 256):
        units(s, bs, out)
    bound_measured(df, out)
    estimated_vs_measured(df, profile_dir, out)
    cache_by_batch(df, out)
    show = s[s.batch_size == s.batch_size.max()][["model", "kind", "time_share_pct", "dram_GBps", "l2_hit_pct",
                                                    "tensor_pct", "fma_pct", "bound"]]
    print(show.round(1).to_string(index=False))
    print(f"\nsaved plots and ncu_summary.csv in {out}")


if __name__ == "__main__":
    main()
