"""Every vLLM internal that plugin.py and runner.py rely on, checked against real source.

Source of truth, in order:
  1. VFAULT_VLLM_SRC=<dir containing vllm/>  (a checkout of the pinned tag), or
  2. the installed vllm package (on the cluster).
If neither exists the test is skipped, never faked.
"""

import ast
import os
from pathlib import Path

import pytest

from vfault import VLLM_PINNED


def _src_root() -> Path | None:
    if os.environ.get("VFAULT_VLLM_SRC"):
        return Path(os.environ["VFAULT_VLLM_SRC"])
    try:
        import importlib.util
        spec = importlib.util.find_spec("vllm")
        return Path(spec.origin).parent.parent if spec else None
    except Exception:
        return None


ROOT = _src_root()
pytestmark = pytest.mark.skipif(ROOT is None or not (ROOT / "vllm").exists(),
                                reason="no vLLM source available")


def _tree(rel: str) -> ast.Module:
    return ast.parse((ROOT / rel).read_text())


def _methods(tree: ast.Module, cls: str) -> dict[str, ast.FunctionDef]:
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == cls:
            return {n.name: n for n in node.body if isinstance(n, ast.FunctionDef)}
    raise AssertionError(f"class {cls} not found")


def _params(fn: ast.FunctionDef) -> list[str]:
    return [a.arg for a in fn.args.args]


def test_installed_version_matches_pin():
    if os.environ.get("VFAULT_VLLM_SRC"):
        pytest.skip("checking a source tree, not an installation")
    from importlib import metadata
    assert metadata.version("vllm") == VLLM_PINNED


def test_scheduler_hook_points():
    m = _methods(_tree("vllm/v1/core/sched/scheduler.py"), "Scheduler")
    assert "schedule" in m and "update_from_output" in m and "__init__" in m
    assert _params(m["update_from_output"])[1:] == ["scheduler_output", "model_runner_output"]
    assert "reset_running_requests" in _params(m["reset_prefix_cache"])
    src = ast.unparse(m["__init__"])
    for attr in ("self.requests", "self.running", "self.waiting",
                 "self.encoder_cache_mismatch_reqs", "self.vllm_config"):
        assert attr in src, attr
    # The per-request error channel is drained inside update_from_output.
    assert "encoder_cache_mismatch_reqs" in ast.unparse(m["update_from_output"])
    assert "FINISHED_ERROR" in ast.unparse(m["update_from_output"])


def test_engine_core_calls_the_hooked_methods():
    src = (ROOT / "vllm/v1/engine/core.py").read_text()
    assert "self.scheduler.schedule(" in src
    assert "self.scheduler.update_from_output(" in src


def test_request_attributes():
    m = _methods(_tree("vllm/v1/request.py"), "Request")
    assert "num_output_tokens" in m
    init = ast.unparse(m["__init__"])
    for attr in ("self.num_computed_tokens", "self.num_preemptions", "self.status"):
        assert attr in init


def test_engine_request_id_format():
    src = (ROOT / "vllm/v1/engine/input_processor.py").read_text()
    assert 'f"{request.external_req_id}-{random_uuid():.8}"' in src
    chat = (ROOT / "vllm/entrypoints/openai/chat_completion/serving.py").read_text()
    assert 'f"chatcmpl-{self._base_request_id(raw_request, request.request_id)}"' in chat
    base = (ROOT / "vllm/entrypoints/serve/engine/serving.py").read_text()
    assert 'raw_request.headers.get("X-Request-Id")' in base


def test_plugin_group_and_env_flags():
    assert 'DEFAULT_PLUGINS_GROUP = "vllm.general_plugins"' in (ROOT / "vllm/plugins/__init__.py").read_text()
    envs = (ROOT / "vllm/envs.py").read_text()
    for flag in ("VLLM_BATCH_INVARIANT", "VLLM_KEEP_ALIVE_ON_ENGINE_DEATH",
                 "VLLM_SERVER_DEV_MODE", "VLLM_PLUGINS"):
        assert f'"{flag}"' in envs


def test_chat_request_accepts_token_id_logprobs():
    src = (ROOT / "vllm/entrypoints/openai/chat_completion/protocol.py").read_text()
    assert "return_tokens_as_token_ids" in src


def test_abort_is_not_raised_as_an_error():
    # Basis of the F05 hypothesis: only finish_reason == "error" becomes GenerationError.
    src = (ROOT / "vllm/entrypoints/generate/base/serving.py").read_text()
    fn = _methods(ast.parse(src), next(
        n.name for n in ast.walk(ast.parse(src)) if isinstance(n, ast.ClassDef)
        and "_raise_if_error" in {f.name for f in n.body if isinstance(f, ast.FunctionDef)}))
    body = ast.unparse(fn["_raise_if_error"])
    assert "finish_reason == 'error'" in body and "abort" not in body


def test_dev_routes_exist():
    cache = (ROOT / "vllm/entrypoints/serve/dev/cache/api_router.py").read_text()
    assert '"/reset_prefix_cache"' in cache and "reset_running_requests" in cache
    rl = (ROOT / "vllm/entrypoints/rl/online/api_router.py").read_text()
    assert '@router.post("/pause")' in rl and '@router.post("/resume")' in rl
    assert "mode: Annotated[PauseMode, Query()]" in rl
    # "keep" must be a legal PauseMode: it is what the admission barrier relies on.
    eng = (ROOT / "vllm/v1/engine/__init__.py").read_text()
    assert 'PauseMode = Literal["abort", "wait", "keep"]' in eng
