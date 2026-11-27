#!/usr/bin/env bash
# One-time setup on the cluster's LOGIN node (compute nodes have no internet).
#
#   export VF_ROOT=/scratch/<project>/$USER/vfault   # big, fast storage
#   module load <a python >= 3.11 module>     # name comes from cluster_env.txt
#   bash scripts/setup_cluster.sh
#
# Downloads (all pinned, all verified):
#   * vllm==0.33.0 and its deps from PyPI into $VF_ROOT/venv           (~6 GB)
#   * meta-llama/Llama-3.1-8B-Instruct @ 0e9e39f2, safetensors only     (~16 GB)
#     -> needs a Hugging Face account that has accepted Meta's license, logged in
#        with `hf auth login` or HF_TOKEN set. The token is never written by this script.
#   * GSM8K train/test from github.com/openai/grade-school-math @ 3101c7d5 (~5 MB),
#     checked against the git blob hashes recorded in src/vfault/workload.py
set -euo pipefail

: "${VF_ROOT:?set VF_ROOT to a directory on scratch storage}"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
PY="${VF_PYTHON:-python3}"
MODEL_REV=0e9e39f249a16976918f6564b8830bc894c89659
GSM_COMMIT=3101c7d5072418e28b9008a6636bde82a006892c

"$PY" - <<'EOF'
import sys
assert sys.version_info >= (3, 11), f"vLLM 0.33.0 needs Python >= 3.11, this is {sys.version}"
EOF

mkdir -p "$VF_ROOT"/{models,data/gsm8k,hf,vllm_cache,results}

echo "== [1/5] venv + vllm==0.33.0 (pip shows its own progress; ~5-10 min)"
[ -d "$VF_ROOT/venv" ] || "$PY" -m venv "$VF_ROOT/venv"
# shellcheck disable=SC1091
source "$VF_ROOT/venv/bin/activate"
pip install --upgrade pip
pip install "vllm==0.33.0"
pip install -e "$REPO[dev]"
python -c "import vllm, openai, httpx; print('vllm', vllm.__version__, '| openai', openai.__version__, '| httpx', httpx.__version__)"

echo "== [2/5] model download, ~16 GB (progress bars below)"
export HF_HOME="$VF_ROOT/hf"
python - <<EOF
from huggingface_hub import snapshot_download
p = snapshot_download("meta-llama/Llama-3.1-8B-Instruct", revision="$MODEL_REV",
                      local_dir="$VF_ROOT/models/Llama-3.1-8B-Instruct",
                      allow_patterns=["*.json", "*.safetensors", "tokenizer*"])
print("model at", p)
EOF

echo "== [3/5] GSM8K download + hash check"
for f in train.jsonl test.jsonl; do
  curl -sfL -o "$VF_ROOT/data/gsm8k/$f" \
    "https://raw.githubusercontent.com/openai/grade-school-math/$GSM_COMMIT/grade_school_math/data/$f"
done
python - <<EOF
import hashlib, pathlib, sys
sys.path.insert(0, "$REPO/src")
from vfault.workload import GSM8K_BLOBS
for name, want in GSM8K_BLOBS.items():
    data = pathlib.Path("$VF_ROOT/data/gsm8k", name).read_bytes()
    got = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()  # git's blob hash
    assert got == want, f"{name}: blob hash {got} != {want}"
    print("verified", name, got)
EOF

echo "== [4/5] tests (incl. every vLLM hook checked against the installed 0.33.0 source)"
(cd "$REPO" && python -m pytest -q)

echo "== [5/5] writing $VF_ROOT/env.sh"
cat > "$VF_ROOT/env.sh" <<EOF
# source this in every job
source "$VF_ROOT/venv/bin/activate"
export HF_HOME="$VF_ROOT/hf" HF_HUB_OFFLINE=1
export VLLM_CACHE_ROOT="$VF_ROOT/vllm_cache"   # torch.compile cache survives across jobs
export MODEL="$VF_ROOT/models/Llama-3.1-8B-Instruct"
export VF_DATA="$VF_ROOT/data/gsm8k" VF_RESULTS="$VF_ROOT/results" VF_REPO="$REPO"
EOF
echo "setup done; jobs should 'source $VF_ROOT/env.sh'"
