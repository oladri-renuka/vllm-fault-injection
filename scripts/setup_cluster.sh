#!/usr/bin/env bash
# One-time setup on the cluster's LOGIN node (compute nodes have no internet).
#
#   export VF_ROOT=/scratch/<project>/$USER/vfault
#   bash scripts/setup_cluster.sh 2>&1 | tee setup.log
#
# Cluster specifics (from scripts/cluster_discover.sh, 2026-11-27):
#   * Lmod python modules stop at 3.10; vLLM 0.33.0 needs >= 3.11. /usr/bin/python3.11
#     exists but has no Python.h (RHEL ships headers in python3.11-devel, not installed),
#     and Triton needs them at runtime. So by default this script installs a standalone
#     CPython 3.12.16 (astral-sh/python-build-standalone release 20261110, the build uv
#     uses), SHA-256 pinned, into $VF_ROOT/python. Set VF_PYTHON to use another interpreter.
#   * $HOME has a ~9.8 GB quota and is mostly full, so EVERY cache (pip, HF, triton,
#     torch inductor, flashinfer, vllm compile) is redirected to $VF_ROOT on scratch.
#
# Downloads (all pinned, all verified):
#   * vllm==0.33.0 and its deps from PyPI into $VF_ROOT/venv           (~8 GB)
#   * meta-llama/Llama-3.1-8B-Instruct @ 0e9e39f2, safetensors only     (~16 GB)
#     -> needs a Hugging Face token whose account accepted Meta's license (HF_TOKEN
#        env or `hf auth login`). The token is only read, never written or printed.
#   * GSM8K train/test from github.com/openai/grade-school-math @ 3101c7d5 (~5 MB),
#     checked against the git blob hashes recorded in src/vfault/workload.py
set -euo pipefail

: "${VF_ROOT:?set VF_ROOT to a directory on scratch storage}"
# Isolate from whatever the login shell exports for other projects: a PYTHONPATH that
# points into another project's venv broke pip on the cluster (PermissionError while
# scanning it), and would mix foreign packages into vLLM's environment.
unset PYTHONPATH PYTHONHOME PYTHONSTARTUP
export PYTHONNOUSERSITE=1
REPO="$(cd "$(dirname "$0")/.." && pwd)"
PBS_TAG=20261110
PBS_FILE="cpython-3.12.16+${PBS_TAG}-x86_64-unknown-linux-gnu-install_only.tar.gz"
PBS_SHA256=c2f87d4b4e8db3abddb0f116c6ccfc503d0cbdbb9ee8faacddad1b679ec12e99
MODEL_REV=0e9e39f249a16976918f6564b8830bc894c89659
GSM_COMMIT=3101c7d5072418e28b9008a6636bde82a006892c

case "$VF_ROOT" in
  "$HOME"/*|"$HOME") echo "VF_ROOT is under \$HOME (small quota); use /scratch/..."; exit 1;;
esac
mkdir -p "$VF_ROOT"/{models,data/gsm8k,hf,vllm_cache,results,cache,tmp}

# Keep every cache off the home quota, for this script and (via env.sh) for jobs.
export PIP_CACHE_DIR="$VF_ROOT/cache/pip" XDG_CACHE_HOME="$VF_ROOT/cache"
export HF_HOME="$VF_ROOT/hf" TMPDIR="$VF_ROOT/tmp"

echo "== [0/5] preflight"
if [ -n "${VF_PYTHON:-}" ]; then
  PY="$VF_PYTHON"
else
  PY="$VF_ROOT/python/bin/python3.12"
  if [ ! -x "$PY" ]; then
    echo "installing standalone CPython 3.12.16 (python-build-standalone $PBS_TAG, ~68 MB)"
    curl -sfL -o "$VF_ROOT/tmp/$PBS_FILE" \
      "https://github.com/astral-sh/python-build-standalone/releases/download/$PBS_TAG/${PBS_FILE//+/%2B}"
    echo "$PBS_SHA256  $VF_ROOT/tmp/$PBS_FILE" | sha256sum -c -   # aborts on mismatch
    tar -xzf "$VF_ROOT/tmp/$PBS_FILE" -C "$VF_ROOT"           # unpacks to $VF_ROOT/python
    rm -f "$VF_ROOT/tmp/$PBS_FILE"
  fi
fi
"$PY" - <<'EOF'
import sys, sysconfig, os
assert sys.version_info >= (3, 11), f"need Python >= 3.11, got {sys.version}"
print("python", sys.version.split()[0], sys.executable)
inc = sysconfig.get_paths()["include"]
# Triton (used by vLLM and torch.compile) builds a small C extension at runtime.
if not os.path.exists(os.path.join(inc, "Python.h")):
    sys.exit(f"Python.h missing in {inc}: Triton cannot compile its launcher with this "
             "interpreter. Tell me and I will switch the setup to a standalone Python.")
print("Python.h found in", inc)
import venv, ensurepip  # noqa: F401  (fails here, not halfway through, if absent)
print("venv + ensurepip available")
EOF
# Gated-model access check: a HEAD request for one small file at the pinned revision.
TOKEN="${HF_TOKEN:-$(cat "$HOME/.cache/huggingface/token" 2>/dev/null || true)}"
[ -n "$TOKEN" ] || { echo "no HF token (set HF_TOKEN or run hf auth login)"; exit 1; }
code=$(curl -s -o /dev/null -w '%{http_code}' -I -L -H "Authorization: Bearer $TOKEN" \
  "https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct/resolve/$MODEL_REV/config.json")
case "$code" in
  200) echo "HF token has access to meta-llama/Llama-3.1-8B-Instruct";;
  401|403) echo "HF token lacks access ($code): accept the license at huggingface.co/meta-llama/Llama-3.1-8B-Instruct"; exit 1;;
  *) echo "unexpected HTTP $code from Hugging Face"; exit 1;;
esac
export HF_TOKEN="$TOKEN"
df -h "$VF_ROOT" | tail -1

echo "== [1/5] venv + vllm==0.33.0 (pip shows its own progress; ~5-10 min)"
[ -d "$VF_ROOT/venv" ] || "$PY" -m venv "$VF_ROOT/venv"
# shellcheck disable=SC1091
source "$VF_ROOT/venv/bin/activate"
pip install --upgrade pip
# llguidance (vLLM pins >=1.7.0,<1.8.0) publishes x86_64 Linux wheels only for glibc >= 2.31
# (cp39-abi3-manylinux_2_31); the cluster is RHEL 8 with glibc 2.28, so it must be built
# from its Rust source. The login node caps threads per user and the default parallel
# build/link hit that cap ("Resource temporarily unavailable"), so build it alone with
# few jobs and a single-threaded linker, then let the vllm install reuse the wheel.
# Every other compiled dependency (vllm manylinux_2_28, xgrammar 2_28, outlines-core 2_17)
# ships a wheel that runs on glibc 2.28.
mkdir -p "$VF_ROOT/wheels"
if ! ls "$VF_ROOT"/wheels/llguidance-1.7.6-*.whl >/dev/null 2>&1; then
  echo "building llguidance 1.7.6 from source (no glibc-2.28 wheel exists; ~5-10 min)"
  CARGO_BUILD_JOBS=2 CARGO_PROFILE_RELEASE_CODEGEN_UNITS=2 \
  RUSTFLAGS="-C link-arg=-Wl,--threads=1" \
    pip wheel --no-deps "llguidance==1.7.6" -w "$VF_ROOT/wheels"
fi
pip install "$VF_ROOT"/wheels/llguidance-1.7.6-*.whl
pip install "vllm==0.33.0"
pip install -e "$REPO[dev]"
python -c "import vllm, openai, httpx, torch; print('vllm', vllm.__version__, '| torch', torch.__version__, 'cuda', torch.version.cuda, '| openai', openai.__version__, '| httpx', httpx.__version__)"

echo "== [2/5] model download, ~16 GB (progress bars below)"
python - <<EOF
from huggingface_hub import snapshot_download
p = snapshot_download("meta-llama/Llama-3.1-8B-Instruct", revision="$MODEL_REV",
                      local_dir="$VF_ROOT/models/Llama-3.1-8B-Instruct",
                      allow_patterns=["*.json", "*.safetensors", "tokenizer*"],
                      ignore_patterns=["original/*"])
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
unset PYTHONPATH PYTHONHOME PYTHONSTARTUP
export PYTHONNOUSERSITE=1
source "$VF_ROOT/venv/bin/activate"
export HF_HOME="$VF_ROOT/hf" HF_HUB_OFFLINE=1
export XDG_CACHE_HOME="$VF_ROOT/cache" PIP_CACHE_DIR="$VF_ROOT/cache/pip"
export TRITON_CACHE_DIR="$VF_ROOT/cache/triton" TORCHINDUCTOR_CACHE_DIR="$VF_ROOT/cache/inductor"
export FLASHINFER_WORKSPACE_BASE="$VF_ROOT/cache"
export VLLM_CACHE_ROOT="$VF_ROOT/vllm_cache"   # torch.compile cache survives across jobs
export MODEL="$VF_ROOT/models/Llama-3.1-8B-Instruct"
export VF_DATA="$VF_ROOT/data/gsm8k" VF_RESULTS="$VF_ROOT/results" VF_REPO="$REPO"
EOF
du -sh "$VF_ROOT"/venv "$VF_ROOT"/models 2>/dev/null || true
echo "setup done; jobs should 'source $VF_ROOT/env.sh'"
