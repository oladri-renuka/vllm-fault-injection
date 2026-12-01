#!/usr/bin/env bash
# Run the Python runtime (interpreter + venv) from node-local storage instead of scratch.
#
# Why: on the cluster, importing vLLM from the venv on /scratch (Lustre) took 16.5 min to reach
# argument parsing in smoke job 24361179, and a restart on the same node was slower still
# (torch loaded at 7m31s vs 3m31s), so the 20-min server-ready limit was hit before the
# model even loaded. Imports open tens of thousands of small files, and Lustre metadata
# lookups are slow, especially with other jobs reading the same venv. One large sequential
# read is fast on scratch (model shards hashed at ~300 MB/s), so the runtime is shipped to
# each job as tar archives and unpacked onto local disk.
#
# Packing is itself bound by per-file open latency: a single tar on the login node wrote
# ~1 GB in 20 min and then 1.5 MB/min. So the file list is split round-robin into N shards
# that are archived concurrently (the waits overlap), in a CPU job rather than on the
# shared login node, whose sessions also drop:
#
#   sbatch -A <account> slurm/pack_runtime.sbatch   # once, and again after any pip install
#   source scripts/stage_runtime.sh stage               # in a GPU job, after env.sh
#
# $VF_ROOT/runtime/ holds part-dirs.tar (every directory), part-00..NN.tar (files and
# symlinks), files.txt (the full list, used to check the unpacked count) and runtime.info,
# which is written last and marks the set complete. Unpacking elsewhere needs the venv's
# absolute paths rewritten (pyvenv.cfg, script shebangs, activate scripts, bin/python
# symlinks), which `stage` does and then checks. The editable vfault install points at
# the repo, which stays where it is.

_vf_pack() {
  set -euo pipefail
  : "${VF_ROOT:?set VF_ROOT}"
  local n=${VF_PACK_SHARDS:-16} out="$VF_ROOT/runtime" tmp="$VF_ROOT/runtime.partial"
  local t0=$SECONDS total l k p running bytes rc=0
  local -a pids=()
  rm -rf "$tmp" && mkdir -p "$tmp"
  echo "== [1/4] listing $VF_ROOT/{python,venv} (directory reads only)"
  (cd "$VF_ROOT" && find python venv -type d) > "$tmp/dirs.txt"
  (cd "$VF_ROOT" && find python venv ! -type d) > "$tmp/files.txt"
  total=$(wc -l < "$tmp/files.txt")
  echo "  $(wc -l < "$tmp/dirs.txt") directories, $total files/links, listed in $((SECONDS - t0))s"
  split -n "r/$n" -d -a 2 "$tmp/files.txt" "$tmp/list."
  echo "== [2/4] archiving in $n parallel shards -> $tmp"
  tar -cf "$tmp/part-dirs.tar" -C "$VF_ROOT" --no-recursion -T "$tmp/dirs.txt"
  for l in "$tmp"/list.*; do
    k=${l##*.}
    tar -cf "$tmp/part-$k.tar" -C "$VF_ROOT" --no-recursion -T "$l" &
    pids+=($!)
  done
  while :; do
    running=0
    for p in "${pids[@]}"; do kill -0 "$p" 2>/dev/null && running=$((running + 1)); done
    bytes=$(du -cb --apparent-size "$tmp"/part-*.tar | tail -1 | cut -f1)
    echo "  $(date +%T)  shards done $((n - running))/$n  written $((bytes >> 20)) MiB  elapsed $((SECONDS - t0))s"
    [ "$running" -eq 0 ] && break
    sleep 30
  done
  for p in "${pids[@]}"; do wait "$p" || rc=1; done
  [ "$rc" -eq 0 ] || { echo "pack: a shard failed (see tar errors above)"; return 1; }
  rm -f "$tmp"/list.*
  echo "== [3/4] recording what the archives contain"
  env -u PYTHONPATH PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
    "$VF_ROOT/venv/bin/python" - > "$tmp/runtime.info" <<'EOF'
import sys, time
from importlib.metadata import version, PackageNotFoundError
print(f"packed {time.strftime('%Y-%m-%d %H:%M:%S')} from {sys.prefix}")
for d in ("vllm", "torch", "llguidance", "openai", "httpx"):
    try:
        print(f"{d}=={version(d)}")
    except PackageNotFoundError:
        print(f"{d} NOT INSTALLED")
EOF
  echo "files=$total" >> "$tmp/runtime.info"
  cat "$tmp/runtime.info"
  echo "== [4/4] publishing $out"
  rm -rf "$out" && mv "$tmp" "$out"
  du -ch --apparent-size "$out"/part-*.tar | tail -1
  echo "pack done in $((SECONDS - t0))s"
}

_vf_pick_dest() {  # prints the first node-local directory with room for the unpacked runtime
  local need_mb=$1 cand fstype free_mb
  for cand in "${SLURM_TMPDIR:-}" /tmp /dev/shm; do
    [ -n "$cand" ] && [ -d "$cand" ] && [ -w "$cand" ] || continue
    fstype=$(stat -f -c %T "$cand" 2>/dev/null || echo unknown)
    case "$fstype" in lustre|nfs*|gpfs|unknown) echo "  skip $cand ($fstype)" >&2; continue;; esac
    free_mb=$(df -Pm "$cand" | awk 'NR==2{print $4}')
    if [ "$fstype" = tmpfs ]; then
      # tmpfs (/dev/shm, and /tmp on some nodes) is RAM charged to the job: keep >= 40 GB
      # of the job's memory for vLLM itself.
      local mem_mb=${SLURM_MEM_PER_NODE:-0}
      if [ "$mem_mb" -lt $((need_mb + 40960)) ]; then
        echo "  skip $cand (tmpfs; job memory ${mem_mb} MB < runtime ${need_mb} MB + 40 GB)" >&2; continue
      fi
    fi
    if [ "$free_mb" -lt "$need_mb" ]; then
      echo "  skip $cand ($fstype, ${free_mb} MB free < ${need_mb} MB)" >&2; continue
    fi
    echo "  using $cand ($fstype, ${free_mb} MB free)" >&2
    echo "$cand"; return 0
  done
  return 1
}

_vf_stage() {
  : "${VF_ROOT:?source \$VF_ROOT/env.sh first}"
  local rt="$VF_ROOT/runtime" t0=$SECONDS base dest need_mb bytes want got p rc=0
  local -a pids=()
  if [ ! -f "$rt/runtime.info" ]; then
    echo "stage: $rt is missing or incomplete. Build it with: sbatch -A <account> slurm/pack_runtime.sbatch"
    return 1
  fi
  bytes=$(du -cb --apparent-size "$rt"/part-*.tar | tail -1 | cut -f1)
  echo "== stage [1/4] runtime archives: $(ls "$rt"/part-*.tar | wc -l) files, $((bytes >> 20)) MiB"
  sed 's/^/  /' "$rt/runtime.info"
  need_mb=$(( bytes / 1048576 + 2048 ))
  base=$(_vf_pick_dest "$need_mb") || { echo "stage: no node-local directory has ${need_mb} MB free"; return 1; }
  dest="$base/vfault-rt-${SLURM_JOB_ID:-$$}"
  rm -rf "$dest" && mkdir -p "$dest"
  # Remove the copy when the job script exits, also if staging fails below (matters for
  # tmpfs, which is RAM).
  trap "rm -rf '$dest'" EXIT
  echo "== stage [2/4] unpacking to $dest"
  tar -xf "$rt/part-dirs.tar" -C "$dest"          # directories first, so shards can land in parallel
  for p in "$rt"/part-[0-9]*.tar; do tar -xf "$p" -C "$dest" & pids+=($!); done
  for p in "${pids[@]}"; do wait "$p" || rc=1; done
  [ "$rc" -eq 0 ] || { echo "stage: unpacking a shard failed"; return 1; }
  want=$(sed -n 's/^files=//p' "$rt/runtime.info")
  got=$(cd "$dest" && find python venv ! -type d | wc -l)
  echo "  unpacked $got of $want files/links in $((SECONDS - t0))s"
  [ "$got" -eq "$want" ] || { echo "stage: file count mismatch ($got != $want)"; return 1; }

  echo "== stage [3/4] rewriting absolute paths $VF_ROOT -> $dest"
  local old="$VF_ROOT" f tgt n=0
  sed -i "s#$old/python#$dest/python#g; s#$old/venv#$dest/venv#g" "$dest/venv/pyvenv.cfg"
  # Text files in venv/bin (shebangs of console scripts such as `vllm`, activate scripts).
  for f in "$dest"/venv/bin/*; do
    [ -f "$f" ] && [ ! -L "$f" ] || continue
    if grep -Iq "$old/" "$f" 2>/dev/null; then
      sed -i "s#$old/python#$dest/python#g; s#$old/venv#$dest/venv#g" "$f"; n=$((n + 1))
    fi
  done
  # Symlinks such as venv/bin/python3.12 -> $VF_ROOT/python/bin/python3.12.
  for f in "$dest"/venv/bin/*; do
    [ -L "$f" ] || continue
    tgt=$(readlink "$f")
    case "$tgt" in "$old"/*) ln -sfn "$dest${tgt#"$old"}" "$f"; n=$((n + 1));; esac
  done
  echo "  rewrote $n files/links"

  echo "== stage [4/4] activating and checking nothing still resolves to scratch"
  # shellcheck disable=SC1091
  source "$dest/venv/bin/activate"
  local chk
  chk=$(python - "$dest" <<'EOF'
import sys, shutil, importlib.util as u
dest = sys.argv[1]
paths = {"sys.prefix": sys.prefix, "python": sys.executable, "vllm cli": shutil.which("vllm") or "",
         "vllm pkg": u.find_spec("vllm").origin, "torch pkg": u.find_spec("torch").origin}
bad = [k for k, v in paths.items() if not v.startswith(dest)]
for k, v in paths.items():
    print(f"  {k:10s} {v}")
print("BAD " + ",".join(bad) if bad else "OK")
EOF
)
  echo "$chk"
  case "$chk" in *$'\n'OK|OK) ;; *) echo "stage: runtime still points outside $dest"; return 1;; esac
  export VFAULT_RUNTIME_DIR="$dest"
  echo "stage done in $((SECONDS - t0))s"
}

case "${1:-}" in
  pack)  _vf_pack ;;
  stage) _vf_stage ;;
  *) echo "usage: bash $0 pack (via slurm/pack_runtime.sbatch) | source $0 stage"; return 2 2>/dev/null || exit 2 ;;
esac
