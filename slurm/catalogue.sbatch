#!/usr/bin/env bash
# Full catalogue: every spec in configs/faults, 5 trials each. Estimated 4-5 GPU-hours.
# Resumable: --skip-done skips experiments that already have a summary.json, so a job
# that hits its time limit can simply be resubmitted.
#   sbatch -A <account> slurm/catalogue.sbatch     (defaults: -p gpu-h100 --gres=gpu:h100:1)
#SBATCH --job-name=vfault-catalogue
#SBATCH --time=08:00:00
#SBATCH --partition=gpu-h100
#SBATCH --gres=gpu:h100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=vfault-catalogue-%j.out
set -euo pipefail
: "${VF_ROOT:?export VF_ROOT before sbatch (sbatch forwards the environment)}"
source "$VF_ROOT/env.sh"
cd "$VF_REPO"
# Import vLLM from node-local disk, not scratch (see scripts/stage_runtime.sh for why).
source scripts/stage_runtime.sh stage
# Shared GPU nodes can host other jobs: derive a port nobody else is likely to hold.
PORT=$((20000 + SLURM_JOB_ID % 20000))
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
vfault run configs/faults/*.json --model "$MODEL" --data "$VF_DATA" --out "$VF_RESULTS" --port "$PORT" \
  --skip-done || echo "some experiments failed; see $VF_RESULTS/*/ERROR.txt"
vfault report "$VF_RESULTS"
echo "catalogue: $VF_RESULTS/CATALOGUE.md"
