#!/bin/bash -l
#SBATCH --job-name=vision-ncu
#SBATCH --partition=h100
#SBATCH --gres=gpu:h100:1
#SBATCH --time=06:00:00
#SBATCH --export=NONE
#SBATCH --output=/hnvme/workspace/ihpc180h-thesis_bench/Uzair-Master-Thesis/helma_bench/results/v2.2_results/logs/%x-%j.out
#SBATCH --error=/hnvme/workspace/ihpc180h-thesis_bench/Uzair-Master-Thesis/helma_bench/results/v2.2_results/logs/%x-%j.err
# Nsight Compute: hardware counters per kernel (DRAM bytes, L2 hits, tensor-core / FMA use, measured bound).
#   sbatch run_ncu.sbatch                                                       (default plan, ~1-2 h)
#   sbatch --time=00:20:00 run_ncu.sbatch --models resnet50.a1_in1k --batches 1   (5-minute check)
unset SLURM_EXPORT_ENV

ROOT=/hnvme/workspace/ihpc180h-thesis_bench/Uzair-Master-Thesis
cd $ROOT/helma_bench/script_v2.2

export http_proxy=http://proxy.nhr.fau.de:80
export https_proxy=http://proxy.nhr.fau.de:80
export TORCH_HOME=$ROOT/model
export HF_HOME=$ROOT/model
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

nvidia-smi
apptainer exec --nv --bind /hnvme $ROOT/helma_bench/apptainer/vision_env.sif python ncu_vision.py "$@"
