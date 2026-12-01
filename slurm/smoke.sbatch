#!/usr/bin/env bash
# Smoke test, ~40-55 min on one H100 once the runtime is staged (scripts/stage_runtime.sh) (two of the four experiments restart the server per trial): the fault-free control (does the harness report OK
# for everything?) and one fault from each trigger side, 2 trials each.
#   sbatch -A <account> slurm/smoke.sbatch     (defaults: -p gpu-h100 --gres=gpu:h100:1)
#SBATCH --job-name=vfault-smoke
#SBATCH --time=02:00:00
#SBATCH --partition=gpu-h100
#SBATCH --gres=gpu:h100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=vfault-smoke-%j.out
set -euo pipefail
: "${VF_ROOT:?export VF_ROOT before sbatch (sbatch forwards the environment)}"
source "$VF_ROOT/env.sh"
cd "$VF_REPO"
# Import vLLM from node-local disk, not scratch (see scripts/stage_runtime.sh for why).
source scripts/stage_runtime.sh stage
# Shared GPU nodes can host other jobs: derive a port nobody else is likely to hold.
PORT=$((20000 + SLURM_JOB_ID % 20000))
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
python -c "import torch; assert torch.cuda.is_available(), 'CUDA not usable'; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name())"

SMOKE="$VF_RESULTS/smoke-$SLURM_JOB_ID"
mkdir -p "$SMOKE/specs"
# Same specs as the catalogue, with trials cut to 2 so a broken setup fails fast.
for s in F00_control F15_request_error_stream F01_engine_sigkill_stream F17_ext_sigkill_engine; do
  python - "$s" "$SMOKE/specs" <<'EOF'
import json, sys
s, out = sys.argv[1], sys.argv[2]
spec = json.load(open(f"configs/faults/{s}.json"))
spec["trials"], spec["baseline_runs"] = 2, 2
json.dump(spec, open(f"{out}/{s}.json", "w"), indent=2)
EOF
done
vfault run "$SMOKE"/specs/*.json --model "$MODEL" --data "$VF_DATA" --out "$SMOKE" --port "$PORT"
vfault report "$SMOKE"
cat "$SMOKE/CATALOGUE.md"
