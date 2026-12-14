"""
Code slides: the GPU code that actually ran, line by line, next to what we measured for it.

Each slide shows an excerpt of the kernel source (PyTorch is open source: exact file and lines at the
PyTorch commit in our container, 875d815502; cuDNN and cuBLAS are closed source: there the kernel name
is decoded and the algorithm is shown as commented pseudocode). Lines are coloured by what they do:
  memory read   the maths (FLOPs)   memory write   bookkeeping (index arithmetic, bounds checks, reductions)
On the right: work per output number (counted from the code) and the measured numbers from the run
(experiments.csv / ops.csv + Nsight Compute ncu_ops.csv), so every claim on the slide is either read off
the code or measured.

Called by plot_opbench.py (writes story/09_code_*.png ... 16_code_*.png); can also run alone:
  python plot_code.py ../results/v2.2_results/opbench_<jobid>
"""
import os
import sys
import textwrap

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

COMMIT = "pytorch@875d815502"
TAG = {"L": ("#ece9fb", "memory read"), "C": ("#dcebfb", "the maths (FLOPs)"), "S": ("#fde9d9", "memory write"),
       "I": ("#fbf1cf", "bookkeeping (indices, checks, reductions)"), "P": ("#e5f5ee", "decision")}

# Each card: title, source line, code lines ("X|code", X = tag or space), work-per-output text,
# measured rows [(label, case id)], and the conclusion (only what the code + numbers show).
CARDS = [
    {"file": "code_depthwise_pytorch",
     "title": "Depthwise 3×3 conv, PyTorch's own kernel (EfficientNet, FP32, default NCHW layout)",
     "source": f"aten/src/ATen/native/cuda/DepthwiseConv2d.cu, lines 164-208 ({COMMIT}), shortened",
     "code": [
         "I|CUDA_KERNEL_LOOP_TYPE(linearIndex, totalElements, index_t) {   // 1 thread = 1 output number",
         "I|  int indtmp1 = linearIndex/outputWidth;                  // recover (n, c, h, w):",
         "I|  const int w = linearIndex - indtmp1 * outputWidth;      //   3 more divisions follow",
         "I|  ...",
         " |  acc_t value = biasEnabled ? bias.data()[c] : acc_t(0);",
         " |  for (int kH = 0; kH < KH_LIMIT; ++kH) {                 // 3",
         " |    for (int kW = 0; kW < KW_LIMIT; ++kW) {               //  x 3 = 9 taps",
         "I|      const int h_in = -padHeight + h * strideHeight + kH * dilationHeight;",
         "I|      const int w_in = -padWidth + w * strideWidth + kW * dilationWidth;",
         "I|      if ((h_in >= 0) && (h_in < inputHeight) && (w_in >= 0) && (w_in < inputWidth)) {",
         "I|        const index_t offset = offset0 + h_in * inputWidth + w_in;",
         "C|        value += (static_cast<acc_t>(weight.data()[weightOffset]) *   // read weight,",
         "C|                  static_cast<acc_t>(input.data()[offset]));          // read input, 1 FMA",
         " |      }",
         "I|      ++weightOffset;",
         " |    }",
         " |  }",
         "S|  output.data()[linearIndex] = static_cast<scalar_t>(value);",
         " |}",
     ],
     "work": ["per output number:",
              "  9 multiply-adds = 18 FLOPs",
              "  ~9 x (2 index formulas + 4 bounds checks", "      + 1 offset) integer instructions",
              "  9 inputs + 9 weights read", "    (mostly from cache)",
              "  main memory: ~4 B read + 4 B written",
              "  -> about 2 FLOPs per byte",
              "no shared memory, no tensor cores:", "  one thread computes one output alone"],
     "rows": [("E1 groups=256 (256 ch, 24x24)", "E1_conv_groups/groups256")],
     "so": "The GPU is busy (SM 68%) but mostly with index arithmetic and bounds checks: the multiply-add unit is 28% "
           "busy, tensor cores 0%, memory only 31% busy. 1.8 TFLOP/s."},

    {"file": "code_depthwise_dispatch",
     "title": "Which depthwise kernel runs is decided by one parameter: the memory layout",
     "source": f"aten/src/ATen/native/Convolution.cpp, lines 439-468 and 1288-1295 ({COMMIT}), shortened",
     "code": [
         " |// ConvParams::use_cudnn_depthwise(input, weight)",
         "P|if (cudnn_conv_suggest_memory_format(input, weight) != at::MemoryFormat::Contiguous) {",
         " |  // always use cudnn_depthwise for channels_last format",
         " |  return true;",
         " |}",
         " |if (detail::getCUDAHooks().supportsDepthwiseConvolutionWithCuDNN()) {",
         " |  bool kernel_cond = (use_cudnn(input, weight) &&",
         "P|                      input.scalar_type() == kHalf && // only for FP16",
         " |  ...",
         " |",
         " |// _select_conv_backend(...)",
         " |if (params.is_depthwise(input, weight)) {",
         "P|  if (params.use_cudnn_depthwise(input, weight)) {",
         " |    return ConvBackend::Cudnn;            // -> cuDNN  conv2d_c1_k1_nhwc",
         " |  } ...",
         " |  return ConvBackend::CudaDepthwise2d;     // -> PyTorch conv_depthwise2d_forward_kernel",
         " |}",
     ],
     "work": ["FP32 + NCHW (PyTorch default, our runs):", "  -> PyTorch's kernel (previous slide)",
              "FP32 + channels_last:", "  -> cuDNN's NHWC depthwise kernel",
              "", "same maths, same bytes:", "  2.04 GFLOP, ~0.9 GB per call"],
     "rows": [("NCHW -> PyTorch kernel", "E4_layout/effnet_depthwise_3x3_NCHW"),
              ("channels_last -> cuDNN", "E4_layout/effnet_depthwise_3x3_NHWC")],
     "so": "Changing only memory_format switches the kernel: cuDNN's version streams the data at 1.8 TB/s "
           "(memory-bound) and needs 2.3x less energy for the identical computation."},

    {"file": "code_conv3x3_cudnn",
     "title": "Regular 3×3 conv, cuDNN implicit GEMM (ResNet conv2, closed source: algorithm shown)",
     "source": "kernel sm90_xmma_fprop_implicit_gemm_f32f32_tf32f32_f32_nhwckrsc_nhwc_tilesize128x128x32 (cuDNN)",
     "code": [
         " |# name: sm90 = Hopper | fprop = forward | implicit_gemm | tf32 = tensor-core TF32",
         " |#       nhwckrsc = input NHWC, filter KRSC | tilesize128x128x32 = tile below",
         "L|nchwToNhwc(input); nchwToNhwc(weight)        # PyTorch tensors are NCHW: copy first",
         " |# each thread block owns a tile: 128 output pixels x 128 output channels",
         " |acc[128][128] = 0",
         " |for k0 in range(0, C_in * 3 * 3, 32):           # 256*9 = 2304 terms, 32 at a time",
         "L|    A = gather 3x3 neighbours [128 px x 32]   -> shared memory  # 'implicit': no im2col copy",
         "L|    B = weights               [32 x 128 ch]   -> shared memory",
         "C|    acc += A @ B                  # tensor cores: 128*128*32 FMAs for 2*128*32 values loaded",
         "S|store acc -> output tile",
         "S|nhwcToNchw(output)                             # and copy back",
     ],
     "work": ["per output number:",
              "  9 x 256 channels = 2,304 multiply-adds",
              "  = 4,608 FLOPs (256x the depthwise conv)",
              "each value loaded into shared memory", "  is reused by 128 outputs",
              "  -> ~200 FLOPs per byte of main memory",
              "plus 4 layout-copy kernels around it"],
     "rows": [("E1 groups=1 (256 ch, 24x24)", "E1_conv_groups/groups1"),
              ("E1 groups=256, same tensor", "E1_conv_groups/groups256")],
     "so": "256x the maths of the depthwise conv, for only 2.1x its energy: reuse lets the tensor cores run "
           "(59% busy, 214 TFLOP/s). FLOPs alone do not predict energy."},

    {"file": "code_gemm_cublas",
     "title": "Linear layer = GEMM, cuBLAS (ViT / Swin / ConvNeXt MLP, closed source: algorithm shown)",
     "source": "kernel nvjet_sm90_sss_tf32_192x192_32x4_1x2_h_bz_coopB_bias_TNN (cuBLAS)",
     "code": [
         " |# name: sm90 = Hopper | sss = FP32 in/out/accumulate | tf32 = tensor cores",
         " |#       192x192 = output tile | bias = bias add fused into the store",
         " |# Y[M x N] = X[M x K] @ W[K x N] + b       (M = tokens, K = d, N = 4d)",
         " |acc[192][192] = 0",
         " |for k0 in range(0, K, 32):",
         "L|    A = X[192 rows,  32] -> shared memory",
         "L|    B = W[32, 192 cols]  -> shared memory",
         "C|    acc += A @ B           # every loaded value is used 192 times",
         "S|Y_tile = acc + b          # bias fused: no extra pass over memory",
     ],
     "work": ["FLOPs per byte grows with the width d:",
              "  2*K*N / (4*(K+N)) for K=d, N=4d",
              "  d = 96   -> ~38",
              "  d = 768  -> ~307",
              "the H100 needs ~223 FLOPs/byte", "  to be limited by tensor cores, not memory"],
     "rows": [("E5 d=96  (Swin stage-1 width)", "E5_linear_width/d96"),
              ("E5 d=384 (ViT-S)", "E5_linear_width/d384"),
              ("E5 d=768 (ViT-B)", "E5_linear_width/d768")],
     "so": "Same code, same kernel family: only the width K/N changes. Narrow layers are memory-bound "
           "(67 TFLOP/s); at d=768 the tensor cores are 78% busy (264 TFLOP/s)."},

    {"file": "code_elementwise",
     "title": "Activations and adds: PyTorch's elementwise kernel (ReLU, SiLU, GELU, residual +)",
     "source": f"aten/src/ATen/native/cuda/Loops.cuh:45-75 (elementwise_kernel_helper), ActivationSiluKernel.cu:33, "
               f"ActivationGeluKernel.cu:38 ({COMMIT})",
     "code": [
         " |// vectorized_elementwise_kernel -> elementwise_kernel_helper(f, policy)",
         "L|policy.load(args, idx);                  // 16-byte vector loads (4 floats)",
         " |#pragma unroll",
         " |for (int i = 0; i < elems_per_thread; i++) {",
         "C|  results[i] = std::apply(f, args[i]);   // f = the functor below",
         " |}",
         "S|policy.store(results, idx);              // 16-byte vector stores",
         " |",
         " |// f for SiLU:",
         "C|return x_acc / (opmath_t(1) + ::exp(-x_acc));",
         " |// f for GELU:",
         "C|return x * opmath_t(0.5) * (opmath_t(1) + ::erf(x * kAlpha));",
         " |// f for ReLU: clamp_min(x, 0)     f for add: a + alpha * b",
     ],
     "work": ["per number: read 4 B, write 4 B", "  (add: read 8 B, write 4 B)",
              "maths: ReLU 1 op, SiLU ~5, GELU ~20",
              "  -> 0.1 to 2.5 FLOPs per byte",
              "nothing is reused: each number is", "  touched exactly once"],
     "rows": [("ReLU  (256x256x72x72)", "E8_memory_ops/relu"),
              ("SiLU  (same tensor)", "E8_memory_ops/silu"),
              ("GELU  (same tensor)", "E8_memory_ops/gelu"),
              ("x + y (same tensor)", "E8_memory_ops/add_residual")],
     "so": "ReLU, SiLU and GELU take exactly the same time (memory at 2.1 TB/s, 88% busy): time = bytes / bandwidth. "
           "The extra maths only raises power (397 -> 484 W), so GELU costs 21% more energy than ReLU."},

    {"file": "code_norms",
     "title": "Normalisation: BatchNorm (cuDNN, CNNs) and LayerNorm (PyTorch, transformers + ConvNeXt)",
     "source": f"LayerNorm: aten/src/ATen/native/cuda/layer_norm_kernel.cu, lines 270-306 ({COMMIT}), shortened;"
               " BatchNorm: cuDNN bn_fw_inf_1C11_kernel_NCHW (closed: formula)",
     "code": [
         " |# BatchNorm, inference (cuDNN): per number, scale/shift fixed per channel",
         "L|x = input[n, c, h, w]",
         "C|y = x * scale[c] + shift[c]                 # 1 FMA",
         "S|output[n, c, h, w] = y",
         " |",
         " |// LayerNorm (PyTorch): one block per token row of 768 numbers",
         "I|WelfordDataLN wd = compute_stats<T, rms_norm>(block_row, N, s_data);  // pass 1: mean, var",
         "I|T_ACC rstd_val = c10::cuda::compat::rsqrt(wd.sigma2 + eps);",
         " |for (int i = thrx; i < n_vec_to_read; i += numx) {",
         "L|  vec_t data = X_vec[i];                    // pass 2: read again (from cache)",
         "C|  out.val[ii] = gamma[ii] * (rstd_val * (data.val[ii] - wd.mean)) + beta[ii];",
         "S|  Y_vec[i] = out;",
         " |}",
     ],
     "work": ["BatchNorm: read 4 B, 2 FLOPs, write 4 B",
              "LayerNorm: + a reduction over 768 numbers", "  per token (mean, variance)",
              "both: ~0.25-1 FLOP per byte"],
     "rows": [("BatchNorm (256x256x72x72)", "E8_memory_ops/batchnorm_eval"),
              ("LayerNorm (256x197x768)", "E8_memory_ops/layernorm_vitB")],
     "so": "Both are memory-bound (78% / 76% busy). BatchNorm on the same tensor is 12% slower than ReLU "
           "(1.89 vs 2.12 TB/s). LayerNorm also keeps the SMs 66% busy with its reductions."},

    {"file": "code_softmax",
     "title": "Swin's separate softmax: PyTorch softmax_warp_forward (one warp per row of 49 scores)",
     "source": f"aten/src/ATen/native/cuda/PersistentSoftmax.cuh, softmax_warp_forward, lines ~110-200 ({COMMIT}), shortened",
     "code": [
         " |// row length 49 -> padded to next_power_of_two = 64: 32 threads x 2 values",
         "L|elements[i][it] = src[i*element_count + it*WARP_SIZE];      // read row (padding: -inf)",
         "I|max_value[i] = max_value[i] > elements[i][it] ? max_value[i] : elements[i][it];",
         "I|warp_reduce<acc_t, WARP_BATCH, WARP_SIZE, Max>(max_value);   // max across the warp",
         "C|elements[i][it] = std::exp(elements[i][it] - max_value[i]);",
         "C|sum[i] += elements[i][it];",
         "I|warp_reduce<acc_t, WARP_BATCH, WARP_SIZE, Add>(sum);",
         "C|... elements[i][it] / sum[i] ...",
         "S|dst[...] = ...;                                               // write row",
     ],
     "work": ["per score: read 4 B, ~5 FLOPs, write 4 B",
              "15/64 lanes padding (row 49 of 64)",
              "Swin stage 1: 16,384 windows x 3 heads", "  x 49 rows per call"],
     "rows": [("Swin stage-1 softmax op", "swin_tiny_patch4_window7_224/op009")],
     "so": "Memory-bound (88% busy, 2.0 TB/s): the whole score tensor (0.47 GB per call) is read and written once "
           "more only for the softmax, because Swin's attention is not fused."},

    {"file": "code_attention_fused",
     "title": "Fused attention (PyTorch memory-efficient kernel, CUTLASS) vs written out by hand",
     "source": "kernel fmha_cutlassF_f32_aligned_64x64_rf_sm80 (aten/src/ATen/native/transformers/cuda/"
               "mem_eff_attention/kernel_forward.h): algorithm shown",
     "code": [
         " |# name: f32 = FP32 inputs | 64x64 = query x key tile | sm80 = built for A100",
         " |for each block of 64 queries (per image, per head):",
         "L|    Q = load 64 x 64                              # stays on chip",
         " |    for each block of 64 keys:",
         "L|        K, V = load 64 x 64 each",
         "C|        S = Q @ K^T                               # on chip, never written to memory",
         "I|        running max / running sum (online softmax)",
         "C|        O = O * rescale + softmax(S) @ V",
         "S|    write O (64 x 64)",
         " |",
         " |# by hand (timm's non-fused path): 4 kernels",
         "S|S = (q * scale) @ k^T   -> 197x197 scores written to memory (cuBLAS TF32)",
         "L|P = softmax(S)          -> read + written again",
         "L|O = P @ v               -> read again (cuBLAS TF32)",
     ],
     "work": ["fused: scores stay on chip,", "  3.7x less memory traffic",
              "but 197 tokens fill 4 tiles of 64", "  (last one 8% used),",
              "and only ~19% occupancy"],
     "rows": [("ViT-B fused (SDPA)", "E6_attention/vitB_sdpa_default"),
              ("ViT-B by hand", "E6_attention/vitB_manual")],
     "so": "Fused moves 3.7x fewer bytes yet is 15% slower and costs 15% more energy in FP32: the kernel is "
           "latency-bound (SM 51%, memory 20%), while the hand-written version uses TF32 cuBLAS GEMMs."},
]


def measured(folder):
    frames = [pd.read_csv(os.path.join(folder, f)) for f in ("experiments.csv", "ops.csv")]
    a = pd.concat(frames, ignore_index=True)
    n = pd.read_csv(os.path.join(folder, "ncu_ops.csv"))
    a = a.merge(n[["id", "dram_MB", "sm_busy_pct", "dram_busy_pct", "tensor_pct", "fma_pct", "bound"]], on="id", how="left")
    a["us_img"] = a.us_call / a.images_per_call
    a["mJ_img"] = a.J_call * 1e3 / a.images_per_call
    a["GBps"] = a.dram_MB / a.us_call * 1e3
    return a.set_index("id")


def card(c, data, path):
    fig = plt.figure(figsize=(16, 9))
    fig.text(0.02, 0.955, c["title"], fontsize=17, fontweight="bold", va="top")
    fig.text(0.02, 0.905, c["source"], fontsize=9.5, color="#5f5e5a", va="top")
    # code panel
    top, step = 0.86, min(0.042, 0.64 / max(len(c["code"]), 1))
    for i, line in enumerate(c["code"]):
        tag, text = line[0], line[2:]
        y = top - i * step
        if tag in TAG:
            fig.patches.append(Rectangle((0.02, y - step * 0.78), 0.60, step * 0.92, transform=fig.transFigure,
                                         color=TAG[tag][0], zorder=0))
        fig.text(0.025, y - step * 0.35, text, fontsize=10.2, family="monospace", va="center")
    # legend of colours
    used = [t for t in TAG if any(l[0] == t for l in c["code"])]
    x = 0.02
    for t in used:
        fig.patches.append(Rectangle((x, 0.175), 0.012, 0.022, transform=fig.transFigure, color=TAG[t][0]))
        fig.text(x + 0.016, 0.186, TAG[t][1], fontsize=9.5, va="center")
        x += 0.03 + 0.0062 * len(TAG[t][1])
    # right panel: work per output
    fig.text(0.65, 0.86, "Read off the code", fontsize=12.5, fontweight="bold", va="top")
    for i, w in enumerate(c["work"]):
        fig.text(0.65, 0.82 - i * 0.031, w[:46], fontsize=10.5, va="top", family="monospace")
    # measured table
    y0 = 0.82 - len(c["work"]) * 0.031 - 0.03
    fig.text(0.65, y0, "Measured (batch 256, FP32)", fontsize=12.5, fontweight="bold", va="top")
    y = y0 - 0.045
    for label, cid in c["rows"]:
        if cid not in data.index:
            sys.exit(f"FAILED: code slide {c['file']}: case {cid} not in the results")
        r = data.loc[cid]
        perf = f"{r.TFLOPs:.0f} TFLOP/s" if r.gflops > 0 else f"{r.GBps / 1000:.2f} TB/s"
        fig.text(0.65, y, label, fontsize=10.5, va="top", fontweight="bold")
        fig.text(0.65, y - 0.03,
                 f"{r.us_img:.2f} µs and {r.mJ_img:.2f} mJ per image · {r.power_W:.0f} W · {perf}", fontsize=10, va="top")
        fig.text(0.65, y - 0.057,
                 f"SM {r.sm_busy_pct:.0f}% · memory {r.dram_busy_pct:.0f}% · tensor {r.tensor_pct:.0f}% · "
                 f"FMA {r.fma_pct:.0f}% → {r.bound}", fontsize=10, va="top", color="#3d3d3a")
        y -= 0.1
    # conclusion
    fig.text(0.02, 0.13, textwrap.fill("So: " + c["so"], 150), fontsize=12, va="top",
             bbox=dict(facecolor="#f4f3ef", edgecolor="none", boxstyle="round,pad=0.6"))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def make_cards(folder, out, first=9):
    data = measured(folder)
    os.makedirs(out, exist_ok=True)
    for i, c in enumerate(CARDS):
        card(c, data, os.path.join(out, f"{first + i:02d}_{c['file']}.png"))
    return first + len(CARDS)


if __name__ == "__main__":
    folder = sys.argv[1]
    make_cards(folder, os.path.join(folder, "plots", "story"))
    print("code slides written")
