#!/usr/bin/env bash
# Offline build of llguidance on a CPU compute node (no GPU, a few CPU-SU).
# Run `bash scripts/build_llguidance.sh prepare` on the login node first.
#   export VF_ROOT=/scratch/<project>/$USER/vfault
#   sbatch -A <account> scripts/build_llguidance.sbatch
#SBATCH --job-name=vfault-llg-build
#SBATCH --partition=debug
#SBATCH --time=00:15:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --output=vfault-llg-build-%j.out
set -euo pipefail
: "${VF_ROOT:?export VF_ROOT before sbatch (sbatch forwards the environment)}"
export CARGO_BUILD_JOBS="${SLURM_CPUS_PER_TASK:-16}"
# sbatch runs a spooled copy of this file, so locate the repo via the submit directory.
bash "$SLURM_SUBMIT_DIR/scripts/build_llguidance.sh" build
