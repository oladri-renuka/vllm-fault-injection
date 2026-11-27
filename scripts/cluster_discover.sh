#!/usr/bin/env bash
# Read-only environment discovery for a Slurm cluster. Run on a LOGIN node:
#   bash scripts/cluster_discover.sh > cluster_env.txt 2>&1
# It installs nothing, submits no jobs and spends no allocation. Every probe is
# guarded, so a missing command prints "(absent)" instead of aborting.
#
# Why each section exists:
#   slurm   -> exact GPU partition names and GRES strings for the sbatch files
#              (the cluster docs give gres gpu:a100 / gpu:h100 but not partition names)
#   account -> the -A account to charge GPU hours to
#   modules -> which python / CUDA modules exist (vLLM 0.33.0 needs Python >=3.11)
#   storage -> where the 16 GB bf16 model and results can live (home quotas are small)
#   network -> confirms login node can reach PyPI / Hugging Face (compute nodes cannot)
set +e

section() { printf '\n===== %s =====\n' "$1"; }
probe()   { if command -v "$1" >/dev/null 2>&1; then "$@"; else echo "($1 absent)"; fi; }

section "host"
hostname; date -u; uname -r; cat /etc/os-release 2>/dev/null | grep -E '^(NAME|VERSION)='
echo "USER=$USER HOME=$HOME SHELL=$SHELL"

section "slurm partitions (partition | gres | timelimit | nodes | state)"
probe sinfo -o '%P|%G|%l|%D|%t' --noheader | sort -u

section "slurm GPU node detail"
probe sinfo -N -o '%N|%P|%G|%c|%m|%f' --noheader | grep -iE 'gpu|a100|h100' | sort -u | head -40

section "slurm account associations"
probe sacctmgr -nP show assoc user="$USER" format=cluster,account,partition,qos,grptres

section "allocation balance"
for c in sbalance sbank sbalances; do
  if command -v "$c" >/dev/null 2>&1; then echo "--- $c"; "$c" 2>&1 | head -30; fi
done

section "lmod modules (python / cuda / gcc / containers)"
if type module >/dev/null 2>&1; then
  module -t avail 2>&1 | grep -iE '^(python|cuda|cudnn|gcc|nvhpc|apptainer|singularity|anaconda|miniconda|miniforge)' | sort -u
else
  echo "(module command absent)"
fi

section "system python and containers"
for p in python3 python3.11 python3.12 python3.13 apptainer singularity uv conda git-lfs; do
  printf '%-12s ' "$p"; command -v "$p" || echo "(absent)"
done
python3 --version 2>&1

section "storage"
df -h "$HOME" 2>/dev/null | tail -1
for d in "${SCRATCH_ROOT:-/scratch}"/*/"$USER" "${SCRATCH_ROOT:-/scratch}"/*/user/"$USER"; do
  [ -d "$d" ] && { echo "$d"; df -h "$d" 2>/dev/null | tail -1; }
done
ls -d "${SCRATCH_ROOT:-/scratch}"/* 2>/dev/null | head -20
probe quota -s 2>/dev/null | head -20

section "network from login node"
for u in https://pypi.org/simple/vllm/ https://huggingface.co/api/models/meta-llama/Llama-3.1-8B-Instruct https://download.pytorch.org/whl/; do
  code=$(curl -s -o /dev/null -w '%{http_code}' --max-time 15 "$u")
  echo "$code  $u"
done

section "existing HF cache / token (presence only, never the value)"
[ -n "$HF_HOME" ] && echo "HF_HOME=$HF_HOME"
[ -f "$HOME/.cache/huggingface/token" ] && echo "HF token file present" || echo "no HF token file"
[ -n "$HF_TOKEN" ] && echo "HF_TOKEN env set" || echo "HF_TOKEN env not set"

echo; echo "===== done ====="
