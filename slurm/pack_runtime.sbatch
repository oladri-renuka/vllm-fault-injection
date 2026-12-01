#!/usr/bin/env bash
# Pack $VF_ROOT/{python,venv} into $VF_ROOT/runtime/ (parallel tar shards) on a CPU node.
# GPU jobs unpack it to node-local disk (scripts/stage_runtime.sh). No GPU is used.
# Re-run after any change to the venv (pip install). Prints a progress line every 30 s.
#   export VF_ROOT=/scratch/<project>/$USER/vfault
#   sbatch -A <account> slurm/pack_runtime.sbatch
#SBATCH --job-name=vfault-pack
#SBATCH --time=02:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --output=vfault-pack-%j.out
set -euo pipefail
: "${VF_ROOT:?export VF_ROOT before sbatch (sbatch forwards the environment)}"
echo "pack on $(hostname), $(nproc) cpus, shards=${VF_PACK_SHARDS:-16}"
# sbatch runs a spooled copy of this file, so locate the repo via the submit directory.
bash "$SLURM_SUBMIT_DIR/scripts/stage_runtime.sh" pack
