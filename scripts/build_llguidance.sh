#!/usr/bin/env bash
# Build llguidance 1.7.6 (required by vLLM 0.33.0) from source for the cluster's glibc 2.28.
#
# Why: llguidance's Linux x86_64 wheels need glibc >= 2.31 (cp39-abi3-manylinux_2_31);
# RHEL 8 has 2.28. vLLM cannot be imported without it: backend_guidance.py:219 evaluates
# the class annotation `llguidance.LLMatcher` at import time. Compiling it on the login
# node crashes rustc/lld at the per-user thread cap, so the work is split:
#
#   bash scripts/build_llguidance.sh prepare     # LOGIN node: downloads only, no compiling
#   sbatch -A <account> scripts/build_llguidance.sbatch   # CPU node: offline build
#
# prepare: fetches the llguidance sdist from PyPI, installs its build backend (maturin)
#          into the venv, and runs `cargo fetch --locked` so every crate is on scratch.
# build:   compiles with CARGO_NET_OFFLINE=true on a compute node (which has no internet),
#          writing the wheel to $VF_ROOT/wheels. setup_cluster.sh then installs it.
set -euo pipefail
: "${VF_ROOT:?set VF_ROOT}"
unset PYTHONPATH PYTHONHOME PYTHONSTARTUP
export PYTHONNOUSERSITE=1 XDG_CACHE_HOME="$VF_ROOT/cache" PIP_CACHE_DIR="$VF_ROOT/cache/pip"
export TMPDIR="$VF_ROOT/tmp"
VER=1.7.6
SRC="$VF_ROOT/src/llguidance"
WHEELS="$VF_ROOT/wheels"
# Rust toolchain + crate registry that maturin's bootstrap (puccinialin) already put on
# scratch during the first build attempt; prepare installs them if they are missing.
export RUSTUP_HOME="$VF_ROOT/cache/puccinialin/rustup"
export CARGO_HOME="$VF_ROOT/cache/puccinialin/cargo"
mkdir -p "$SRC" "$WHEELS" "$TMPDIR"
# shellcheck disable=SC1091
source "$VF_ROOT/venv/bin/activate"

toolchain_bin() {
  local d
  d=$(ls -d "$RUSTUP_HOME"/toolchains/*-x86_64-unknown-linux-gnu/bin 2>/dev/null | sort -V | tail -1)
  [ -n "$d" ] && [ -x "$d/cargo" ] || { echo "no Rust toolchain under $RUSTUP_HOME"; return 1; }
  echo "$d"
}

case "${1:-}" in
prepare)
  echo "== [1/4] llguidance $VER sdist"
  # Fetched directly, not with `pip download --no-binary :all:`: pip prepares the sdist's
  # metadata, which installs its build backend (maturin) from source too. maturin is Rust,
  # so that compiles on the login node and stalls. URL and hash from
  # https://pypi.org/pypi/llguidance/1.7.6/json (the sdist entry).
  SDIST="$SRC/llguidance-$VER.tar.gz"
  curl -sfL -o "$SDIST" "https://files.pythonhosted.org/packages/da/91/6bc8bb503dc259e46d253b5424385a54fe06c38a4c7a12befe69a3c2455a/llguidance-$VER.tar.gz"
  echo "db7febbe412ed2015501904646750071d7e00e6df7f85c4b956ad4f206fd2df7  $SDIST" | sha256sum -c -
  rm -rf "$SRC/llguidance-$VER" && tar -xzf "$SDIST" -C "$SRC"
  echo "== [2/4] build backend (version range taken from the sdist's pyproject.toml)"
  REQ=$(python - "$SRC/llguidance-$VER/pyproject.toml" <<'EOF'
import sys, tomllib
print(" ".join(f'"{r}"' for r in tomllib.load(open(sys.argv[1], "rb"))["build-system"]["requires"]))
EOF
)
  echo "build-system requires: $REQ"
  eval pip install "$REQ"
  echo "== [3/4] Rust toolchain"
  # The sdist's rust-toolchain.toml pins channel 1.95.0. The earlier pip build attempt had
  # maturin bootstrap exactly that toolchain into $RUSTUP_HOME. Its binaries are used
  # directly (not through rustup's proxy), so nothing is downloaded at build time.
  if ! toolchain_bin >/dev/null; then
    echo "Rust toolchain not found under $RUSTUP_HOME. Re-run scripts/setup_cluster.sh once"
    echo "(its first llguidance build attempt installs the toolchain before failing), then retry."
    exit 1
  fi
  export PATH="$(toolchain_bin):$PATH"
  cargo --version && rustc --version
  echo "== [4/4] cargo fetch --locked (downloads every crate in the workspace; compiles nothing)"
  (cd "$SRC/llguidance-$VER" && cargo fetch --locked)
  echo "prepare done. Next: sbatch -A <account> scripts/build_llguidance.sbatch"
  ;;
build)
  export PATH="$(toolchain_bin):$PATH" CARGO_NET_OFFLINE=true
  echo "building on $(hostname) with $(nproc) cpus, offline"
  cargo --version && rustc --version
  pip wheel --no-deps --no-build-isolation -w "$WHEELS" "$SRC/llguidance-$VER"
  ls -l "$WHEELS"/llguidance-$VER-*.whl
  echo "build done. Next: re-run scripts/setup_cluster.sh on the login node"
  ;;
*)
  echo "usage: $0 prepare|build"; exit 2;;
esac
