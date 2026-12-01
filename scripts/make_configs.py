"""Generate configs/faults/*.json, the failure catalogue's experiment specs.

Shared base, so experiments differ only in the thing they vary:
  * Llama-3.1-8B-Instruct, bf16, max_model_len 8192, one GPU (uni executor).
  * VLLM_BATCH_INVARIANT=1, so a fault-free rerun is bit-identical regardless of batch
    composition. Any token difference after a fault is then attributable to the fault,
    not to batching numerics. (F13 drops this on purpose to show what it buys.)
  * VLLM_USE_FLASHINFER_SAMPLER=0. vLLM 0.33.0 enables FlashInfer's top-k/top-p sampler by
    default (envs.py:887-891), and its support check (topk_topp_sampler.py:69-100) tests
    the GPU architecture but not whether nvcc exists to JIT-compile the kernel. The cluster's
    GPU nodes have no nvcc, so the engine died in its startup sampler warm-up (smoke job
    24365221). With 0, vLLM uses its PyTorch sampler (forward_native). Decoding here is
    greedy (temperature 0, client.py), which takes the argmax, so no output token changes.
  * 8 concurrent GSM8K requests, 8-shot, max_tokens 256, admitted at one engine step
    through /pause?mode=keep -> /resume.
  * Target: request 3, fault after its 32nd output token. Llama-3.1-8B's GSM8K chains of
    thought run well past 32 tokens; runner.py refuses to run if the baseline shows the
    trigger cannot be reached.

Hypotheses cite the vLLM 0.33.0 code that motivates them, so a result that contradicts
one points at a specific line.

  python scripts/make_configs.py && vfault check configs/faults/*.json
"""

import copy
import json
from pathlib import Path

BASE = {
    "server_args": ["--max-model-len", "8192"],
    "server_env": {"VLLM_BATCH_INVARIANT": "1", "VLLM_USE_FLASHINFER_SAMPLER": "0"},
    "workload": {"n_requests": 8, "shots": 8, "max_tokens": 256, "stream": True, "seed": 0,
                 "admission_barrier": True},
    "trials": 5,
    "baseline_runs": 3,
    "client_read_timeout_s": 120.0,
    "post_fault_probe": True,
}
TRIG = {"request_index": 3, "after_output_tokens": 32}
FT_ARGS = ["--enable-fault-tolerance", "--data-parallel-rank", "0"]

EXPS = [
    dict(id="F00_control", title="No fault (harness false-positive control)",
         fault={"kind": "none"},
         hypothesis="With nothing injected every request is OK; any other label is a "
                    "harness false positive and bounds the error of every other entry."),

    # --- worker / engine process death -------------------------------------------------
    dict(id="F01_engine_sigkill_stream", title="EngineCore SIGKILL mid-decode, streaming",
         fault={"kind": "engine_sigkill", "trigger": TRIG},
         hypothesis="The front end's liveness monitor marks the engine dead "
                    "(core_client.py:836) and in-flight streams receive an {'error'} chunk "
                    "followed by a normal [DONE] (chat_completion/serving.py:503-507): "
                    "CLEAN_ERROR for all 8, then the API server exits (launcher.py:336)."),
    dict(id="F02_engine_sigkill_nonstream", title="EngineCore SIGKILL mid-decode, non-streaming",
         fault={"kind": "engine_sigkill", "trigger": TRIG},
         workload_patch={"stream": False},
         hypothesis="Non-streaming requests get an HTTP 500 with the generic "
                    "EngineDeadError.CLIENT_MESSAGE, and the API server exits afterwards."),
    dict(id="F03_engine_sigkill_keepalive", title="EngineCore SIGKILL with VLLM_KEEP_ALIVE_ON_ENGINE_DEATH=1",
         fault={"kind": "engine_sigkill", "trigger": TRIG},
         env_patch={"VLLM_KEEP_ALIVE_ON_ENGINE_DEATH": "1"},
         hypothesis="The API server stays up with a dead engine: /health is not 200 and "
                    "every later request fails, so the post-fault probe is a CLEAN_ERROR, "
                    "not SERVER_DOWN."),
    dict(id="F17_ext_sigkill_engine", title="EngineCore SIGKILL fired by the client at 32 seen tokens",
         fault={"kind": "ext_sigkill_engine", "trigger": TRIG},
         hypothesis="Same client outcome as F01, but token counts at failure vary across "
                    "trials because the engine is ahead of the client when the signal lands; "
                    "the label-plus-token-count reproducibility is lower than F01's."),
    dict(id="F18_ext_sigkill_api", title="API-server (front end) SIGKILL mid-stream",
         fault={"kind": "ext_sigkill_api", "trigger": TRIG},
         hypothesis="All 8 connections are torn down by the kernel. The client sees a "
                    "transport error (DROPPED); whether the openai SDK raises depends on "
                    "whether the chunked stream is cut (incomplete chunk -> httpx error)."),

    # --- unhandled engine-step error -------------------------------------------------
    dict(id="F04_engine_exception_stream", title="Unhandled exception in the engine step",
         fault={"kind": "engine_exception", "trigger": TRIG},
         hypothesis="Without fault tolerance the exception escapes run_busy_loop "
                    "(fault_tolerant_wrapper re-raises, engine_core_sentinel.py), the engine "
                    "dies, and all co-batched requests fail exactly as in F01."),
    dict(id="F05_engine_exception_ft", title="Same exception with --enable-fault-tolerance + retry",
         fault={"kind": "engine_exception", "trigger": TRIG},
         args_patch=FT_ARGS, ft_retry_after_s=2.0,
         hypothesis="FT mode aborts every in-flight request (on_fault -> FINISHED_ABORTED) "
                    "and abort is not an error finish (_raise_if_error only checks 'error'), "
                    "so streams end with finish_reason='abort' and [DONE]: TRUNCATED_FLAGGED, "
                    "invisible to callers that only check for 'length'. vLLM may also refuse "
                    "this config for a dense model (arg_utils.py:2450 needs external-LB DP)."),

    # --- GPU memory -------------------------------------------------------------------
    dict(id="F06_cuda_oom_balloon", title="Real CUDA OOM: device filled after the allocator cache is released",
         fault={"kind": "cuda_oom_balloon", "trigger": TRIG,
                "params": {"leave_mib": 0, "hold_steps": -1, "empty_cache": True}},
         hypothesis="Decode steps replay CUDA graphs from a private memory pool, so the first "
                    "real allocation failure comes from code outside the graphs (sampler / "
                    "logprobs); the OOM escapes the step and kills the engine like F04."),
    dict(id="F07_cuda_oom_balloon_cached", title="GPU memory filled, allocator cache left to vLLM",
         fault={"kind": "cuda_oom_balloon", "trigger": TRIG,
                "params": {"leave_mib": 0, "hold_steps": -1, "empty_cache": False}},
         hypothesis="vLLM pre-reserves KV cache and keeps its activation blocks cached, so "
                    "taking only the device's free memory does not cause an OOM: every "
                    "request is OK."),
    dict(id="F08_ext_gpu_hog", title="Co-tenant process grabs the GPU's free memory",
         fault={"kind": "ext_gpu_hog", "trigger": TRIG, "params": {"gib": 40, "hold_s": 30}},
         hypothesis="As F07 from outside: the hog takes whatever vLLM left free "
                    "(1 - gpu_memory_utilization), vLLM continues unaffected."),
    dict(id="F19_oom_long_context", title="Real CUDA OOM while long-context prefills are still in flight",
         fault={"kind": "cuda_oom_balloon",
                "trigger": {"request_index": 0, "after_output_tokens": 1},
                "params": {"leave_mib": 0, "hold_steps": -1, "empty_cache": True}},
         workload_patch={"shots": 40},
         hypothesis="With ~6k-token prompts, chunked prefill of the later requests is still "
                    "running when request 0 emits its first token; a prefill chunk needs "
                    "fresh activation memory, so the OOM fires within a step or two and kills "
                    "every request, including ones that never produced a token (EMPTY or "
                    "CLEAN_ERROR depending on whether headers were sent)."),

    # --- stalls / OS preemption -----------------------------------------------------
    dict(id="F09_engine_stall_10s", title="Engine busy loop blocked for 10 s",
         fault={"kind": "engine_stall", "trigger": TRIG, "params": {"seconds": 10}},
         hypothesis="Nothing fails: every request is LATENCY_CLIFF with identical tokens. "
                    "No watchdog notices a 10 s stall (the liveness monitor only checks "
                    "process death)."),
    dict(id="F10_ext_sigstop_engine_30s", title="EngineCore SIGSTOP for 30 s (OS-level preemption)",
         fault={"kind": "ext_sigstop_engine", "trigger": TRIG, "params": {"seconds": 30}},
         hypothesis="A stopped process is not a dead one, so the engine is never declared "
                    "dead; requests resume after SIGCONT with identical tokens: LATENCY_CLIFF."),

    # --- scheduler preemption / KV eviction -----------------------------------------
    dict(id="F11_preempt_all", title="All running requests preempted and KV dropped mid-decode",
         fault={"kind": "preempt_all", "trigger": TRIG},
         hypothesis="Recompute preemption (_preempt_request, scheduler.py:1799) plus "
                    "batch invariance gives bit-identical outputs: OK or LATENCY_CLIFF only. "
                    "Any CORRUPTED/TRUNCATED here is a real bug in the async-scheduling "
                    "stale-output handling (drop_stale_output)."),
    dict(id="F12_preempt_all_sync", title="Same as F11 with async scheduling off",
         fault={"kind": "preempt_all", "trigger": TRIG},
         args_patch=["--no-async-scheduling"],
         hypothesis="Same outcome as F11; if F11 differs, the difference is caused by async "
                    "scheduling."),
    dict(id="F13_preempt_all_no_invariance", title="F11 without batch invariance",
         fault={"kind": "preempt_all", "trigger": TRIG},
         env_patch={"VLLM_BATCH_INVARIANT": "0"},
         hypothesis="Recomputing the KV in a different batch changes floating-point reduction "
                    "order, so some requests diverge, but only at near-ties "
                    "(NUMERIC_DIVERGENCE), not CORRUPTED."),
    dict(id="F14_ext_reset_prefix_cache", title="Preempt-all through the HTTP endpoint at a client-observed point",
         fault={"kind": "ext_reset_prefix_cache", "trigger": TRIG},
         hypothesis="Same labels as F11, but less reproducible token-level firing points, "
                    "since the request races the engine loop."),
    dict(id="N01_natural_kv_pressure", title="Natural KV-cache exhaustion: preemption storm from a small cache",
         fault={"kind": "none"},
         # max-model-len must fit in the forced cache: with 8192, vLLM refuses to start
         # ("estimated maximum model length is 2544", catalogue job 24370178). The longest
         # request here is ~1.2k prompt + 256 generated tokens, so 2544 cuts nothing.
         trial_server_args=["--max-model-len", "2544", "--num-gpu-blocks-override", "160"],
         hypothesis="160 blocks x 16 tokens = 2560 tokens of KV. Prefix caching shares the "
                    "~1.2k-token 8-shot header, but each request still needs ~350 private "
                    "tokens (question + up to 256 generated), so only ~3 of 8 fit and the "
                    "scheduler must preempt repeatedly. With batch invariance, outputs still "
                    "match the unpressured baseline; only latency changes."),

    # --- partial batch failure ------------------------------------------------------
    dict(id="F15_request_error_stream", title="One request fails through vLLM's per-request error channel",
         fault={"kind": "request_error", "trigger": TRIG},
         hypothesis="Only the target fails (FINISHED_ERROR -> GenerationError -> {'error'} "
                    "chunk + [DONE]: CLEAN_ERROR); the 7 co-batched requests are OK: the "
                    "blast radius is one request, unlike F04 where it is the whole batch."),
    dict(id="F16_request_error_nonstream", title="Per-request error, non-streaming",
         fault={"kind": "request_error", "trigger": TRIG},
         workload_patch={"stream": False},
         hypothesis="The target gets an HTTP error status from GenerationError "
                    "(chat_completion/serving.py:988-990), others OK."),
]


def build(e: dict) -> dict:
    out = copy.deepcopy(BASE)
    out.update({k: e[k] for k in ("id", "title", "hypothesis", "fault")})
    out["workload"].update(e.get("workload_patch", {}))
    out["server_args"] = out["server_args"] + e.get("args_patch", [])
    out["server_env"].update(e.get("env_patch", {}))
    for k in ("trial_server_args", "ft_retry_after_s"):
        if k in e:
            out[k] = e[k]
    return out


if __name__ == "__main__":
    d = Path(__file__).resolve().parent.parent / "configs" / "faults"
    d.mkdir(parents=True, exist_ok=True)
    for e in EXPS:
        (d / f"{e['id']}.json").write_text(json.dumps(build(e), indent=2) + "\n")
    print(f"wrote {len(EXPS)} specs to {d}")
