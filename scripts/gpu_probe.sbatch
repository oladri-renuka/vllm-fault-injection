#!/usr/bin/env bash
# One 5-minute single-GPU job that reports what the login node cannot see:
# the NVIDIA driver version (decides which CUDA build of torch/vLLM will load),
# GPU model and memory, and CPU/RAM on the node. Costs ~0.1 GPU-hour.
#
# Submit AFTER filling the partition and account from cluster_env.txt:
#   sbatch -p <gpu-partition> -A <account> --gres=gpu:a100:1 scripts/gpu_probe.sbatch
# (use gpu:h100:1 to probe an H100 node instead)
#SBATCH --job-name=vfault-probe
#SBATCH --time=00:05:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=vfault-probe-%j.out

set +e
echo "node: $(hostname)  job: $SLURM_JOB_ID  gpus: $CUDA_VISIBLE_DEVICES"
nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap --format=csv
nvidia-smi | head -5          # header line carries the max CUDA version the driver supports
nproc; free -g | head -2
ls /tmp >/dev/null && df -h /tmp | tail -1   # node-local scratch for HF/torch compile caches
