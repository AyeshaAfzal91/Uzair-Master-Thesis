# Vision benchmark on Helma H100 — helma_bench/script_v2.2/

Version 2.2 of the benchmark. Same method as `script_v2` (whose code and results stay untouched), plus:
- **Nsight Compute step** (`ncu_vision.py`): measured hardware counters per kernel.
- **`kernels_by_layer.csv`** in the profile: kernels per *exact* layer (e.g. `layer1.1.conv2`, `blocks.7.attn`),
  in the order the layers run, for every batch size.
- **`samples/`** in the energy run: every 0.1 s sample of power, SM clock, temperature and power-cap flag.

All runs use the 7 proposal models, FP32 weights with TF32 math (same as timm), and batch sizes
1, 2, 4, 8, ... doubling until the GPU runs out of memory (Nsight Compute: selected batch sizes).

| Step | Run (GPU) | Plot (no GPU) | Answers |
|---|---|---|---|
| 1. Energy & throughput | `run_bench.sbatch` → `bench_vision.py` | `plot_bench.py` | img/s, J/img, power, SM clock, power cap, memory, largest batch |
| 2. Kernel profile | `run_profile.sbatch` → `profile_vision.py` | `plot_profile.py` | which kernels run, for which layer, how long, launched by which PyTorch op, scaling with batch |
| 3. Hardware counters | `run_ncu.sbatch` → `ncu_vision.py` | `plot_ncu.py` | measured DRAM bytes, L2 hit rate, tensor-core vs FP32-unit use, measured bound |

The three steps must not run at the same time on the same GPU: profiling slows the GPU down,
which would spoil the energy numbers. The chained submit below runs them one after the other.

## Folders

```
helma_bench/
├── apptainer/vision_env.sif      container (used by all sbatch files)
├── script_v1/                    old, not used
├── script_v2/                    previous version (produced results/v2_results)
├── script_v2.2/                  THIS version (11 files)
│   ├── bench_vision.py   plot_bench.py    run_bench.sbatch
│   ├── profile_vision.py plot_profile.py  run_profile.sbatch
│   ├── ncu_vision.py     plot_ncu.py      run_ncu.sbatch
│   └── README.md
└── results/
    ├── v1_results/  v2_results/  (older runs)
    └── v2.2_results/
        ├── logs/                 <job-name>-<jobid>.out (output) and .err (errors)
        ├── bench_<jobid>/        bench.csv, samples/, plots/
        ├── profile_<jobid>/      summary/roles/kernels/kernels_by_layer.csv, gpu.json, traces/, plots/
        └── ncu_<jobid>/          ncu_kernels.csv, run_info.json, reports/, plots/
```
Model weights are cached in `Uzair-Master-Thesis/model/`. Files named `<model>_*.csv` inside a
results folder are per-model pieces of the merged files; you can ignore them.

## Run

```bash
cd /hnvme/workspace/ihpc180h-thesis_bench/Uzair-Master-Thesis/helma_bench/script_v2.2
mkdir -p ../results/v2.2_results/logs        # once: Slurm cannot create the log folder itself

# optional 5-minute check that Nsight Compute works (stops with a clear message if not)
sbatch --time=00:20:00 run_ncu.sbatch --models resnet50.a1_in1k --batches 1

# all three, one after the other (energy ~4 h, profile ~1.5 h, Nsight Compute ~1-2 h)
B=$(sbatch --parsable run_bench.sbatch) && \
P=$(sbatch --parsable --dependency=afterany:$B run_profile.sbatch) && \
N=$(sbatch --parsable --dependency=afterany:$P run_ncu.sbatch) && \
echo "bench $B  profile $P  ncu $N"
```

## Plots (login node, after the jobs finish)

```bash
SIF=/hnvme/workspace/ihpc180h-thesis_bench/Uzair-Master-Thesis/helma_bench/apptainer/vision_env.sif
R=/hnvme/workspace/ihpc180h-thesis_bench/Uzair-Master-Thesis/helma_bench/results/v2.2_results
S=/hnvme/workspace/ihpc180h-thesis_bench/Uzair-Master-Thesis/helma_bench/script_v2.2
apptainer exec --bind /hnvme $SIF python $S/plot_bench.py   $R/bench_<B>
apptainer exec --bind /hnvme $SIF python $S/plot_profile.py $R/profile_<P>
apptainer exec --bind /hnvme $SIF python $S/plot_ncu.py     $R/ncu_<N> $R/profile_<P>
```

## 1. Energy & throughput — bench_<jobid>/

`bench.csv`: one row per model, batch size and repeat — `img_per_s`, `ms_per_batch`, `avg_power_W`,
`J_per_img`, `sm_clock_MHz`, `max_temp_C`, `power_capped_frac`, `peak_mem_GB`, `gflops_per_img`,
`achieved_TFLOPs`. The row with status `OOM` is the first batch size that does not fit.
`samples/all_samples.csv`: every 0.1 s sample of each measurement window (`t_s`, `power_W`, `sm_MHz`,
`temp_C`, `power_capped`, with model, batch size and repeat).

`plots/`: `throughput.png`, `energy.png`, `power.png`, `sm_clock.png`, `memory.png` (✕ = batch that ran
out of memory), `summary.csv` (largest batch, energy at batch 1, lowest energy per image and its batch,
peak throughput).

Method: CUDA graph → 15 s warmup → 3 windows of ≥ 30 s. Energy from the GPU's energy counter.

## 2. Kernel profile — profile_<jobid>/

| File | One row per |
|---|---|
| `summary.csv` | model × batch: time per image (eager and CUDA graph), launch overhead, kernels per image, peak memory |
| `roles.csv` | model × batch × layer type: GPU time, share, GFLOPs, estimated MB, TFLOP/s, GB/s, bound verdict |
| `kernels.csv` | model × batch × kernel: kernel type, layer type, calls, GPU time, share, PyTorch op, grid/block |
| `kernels_by_layer.csv` | model × batch × exact layer × kernel, in run order (e.g. conv1 / conv2 / conv3 of each ResNet block) |
| `gpu.json` | GPU name and peak compute / bandwidth |
| `traces/` | full timelines for batch 1 and 256 (open in https://ui.perfetto.dev) |

`plots/`:

| File | Question |
|---|---|
| `batch1_kernels.csv` | which kernels run at batch 1, for which layer, launched by which PyTorch op, how long |
| `kernel_types_bs1.png`, `_bs256.png`, `kernel_types_by_batch.png` | time per kernel type (matmul, convolution, attention, norm, ...) |
| `layers_bs1.png`, `_bs256.png`, `layers_by_batch.png` | time per layer group (attention, MLP, conv, depthwise conv, norm, ...) |
| `roofline_bs1.png`, `_bs256.png`, `bottlenecks_*.csv` | compute-, memory- or latency-bound per layer (estimated bytes) |
| `time_per_image.png`, `scaling_by_layer.png` | how the cost per image changes with batch size |
| `launch_overhead.png` | where the CPU, not the GPU, is the bottleneck |
| `memory.png`, `max_batch.csv` | where each model runs out of GPU memory (✕ = first batch that did not fit) |

Bytes moved per layer are an estimate (each op reads its inputs and writes its outputs once); FLOPs are counted.

## 3. Hardware counters (Nsight Compute) — ncu_<jobid>/

Needs `ncu` in the container and permission to read GPU counters; the script checks both first and
stops with a clear message if either is missing. Default plan: 6 models at batch 1 and 256 (ViT-B IN-21k
skipped: same kernels as IN-1k) + EfficientNetV2-S at 8, 16, 32, 64.

`ncu_kernels.csv`: one row per kernel of one forward pass: time, DRAM bytes read/written, L2 hit %,
SM and DRAM busy (% of peak), tensor-core and FP32-unit (FMA) busy %, occupancy, kernel type, layer
type (looked up in the profile's `kernels.csv`), and a measured verdict (compute/memory-bound if SMs or
DRAM reach 60 % of peak, else latency-bound). `reports/` holds the raw `.ncu-rep` files (Nsight Compute GUI).

`plots/`: `units_bs1/bs256.png`, `bound_measured.png`, `dram_estimated_vs_measured.png`,
`cache_by_batch.png`, `ncu_summary.csv`. Kernel times under ncu are at ncu's fixed clock: use the
energy run for speed, ncu for *why*.
