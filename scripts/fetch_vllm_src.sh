#!/usr/bin/env bash
# Fetch only the vLLM v0.33.0 source files that tests/test_vllm_hooks.py inspects, so the
# hook checks can run on a machine without vLLM installed (e.g. a laptop):
#   bash scripts/fetch_vllm_src.sh /tmp/vllm-src && VFAULT_VLLM_SRC=/tmp/vllm-src pytest -q
set -euo pipefail
DEST="${1:?usage: fetch_vllm_src.sh <dest-dir>}"
TAG=v0.33.0
FILES=(
  vllm/v1/core/sched/scheduler.py
  vllm/v1/engine/core.py
  vllm/v1/engine/__init__.py
  vllm/v1/engine/input_processor.py
  vllm/v1/request.py
  vllm/entrypoints/openai/chat_completion/serving.py
  vllm/entrypoints/openai/chat_completion/protocol.py
  vllm/entrypoints/serve/engine/serving.py
  vllm/entrypoints/generate/base/serving.py
  vllm/entrypoints/serve/dev/cache/api_router.py
  vllm/entrypoints/rl/online/api_router.py
  vllm/plugins/__init__.py
  vllm/envs.py
)
for f in "${FILES[@]}"; do
  mkdir -p "$DEST/$(dirname "$f")"
  curl -sfL "https://raw.githubusercontent.com/vllm-project/vllm/$TAG/$f" -o "$DEST/$f"
  echo "fetched $f"
done
