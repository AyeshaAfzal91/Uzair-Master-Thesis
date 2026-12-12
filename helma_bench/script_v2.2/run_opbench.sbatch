#!/bin/bash -l
#SBATCH --job-name=vision-opbench
#SBATCH --partition=h100
#SBATCH --gres=gpu:h100:1
#SBATCH --time=04:00:00
#SBATCH --export=NONE
#SBATCH --output=/hnvme/workspace/ihpc180h-thesis_bench/Uzair-Master-Thesis/helma_bench/results/v2.2_results/logs/%x-%j.out
#SBATCH --error=/hnvme/workspace/ihpc180h-thesis_bench/Uzair-Master-Thesis/helma_bench/results/v2.2_results/logs/%x-%j.err
# Every operation of every model, measured alone: kernels, time, energy (step 1), hardware counters (step 2), plots (step 3).
#   sbatch run_opbench.sbatch                                                     (full run, ~1.5-2 h)
#   sbatch --time=00:20:00 run_opbench.sbatch --quick --models resnet50.a1_in1k   (short check)
unset SLURM_EXPORT_ENV
set -e    # any step that fails stops the job: the job then shows as FAILED in sacct, no later step runs

ROOT=/hnvme/workspace/ihpc180h-thesis_bench/Uzair-Master-Thesis
SIF=$ROOT/helma_bench/apptainer/vision_env.sif
OUT=$ROOT/helma_bench/results/v2.2_results/opbench_$SLURM_JOB_ID
cd $ROOT/helma_bench/script_v2.2

export http_proxy=http://proxy.nhr.fau.de:80
export https_proxy=http://proxy.nhr.fau.de:80
export TORCH_HOME=$ROOT/model
export HF_HOME=$ROOT/model
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

nvidia-smi
# step 1: time + energy + kernels of every op and every experiment case
apptainer exec --nv --bind /hnvme $SIF python opbench_vision.py --out $OUT "$@"
# step 2: Nsight Compute counters for exactly the same ops and cases (same folder)
apptainer exec --nv --bind /hnvme $SIF python opbench_vision.py --ncu --out $OUT "$@"
# step 3: plots (only reached if steps 1 and 2 measured everything)
apptainer exec --bind /hnvme $SIF python plot_opbench.py $OUT
echo "ALL STEPS OK: results and plots in $OUT"
