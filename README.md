# vllm-fault-injection: what the client sees when vLLM fails mid-request

**Question.** When a single-node vLLM server hits a failure the communication layer does not
handle (a worker crash mid-decode, a CUDA OOM, a stall, a preemption storm, one bad request in a
batch), what reaches the HTTP client? Specifically: when does damage arrive looking like success?

**Status: catalogue collected on one H100 (Slurm job 24370178).** The results and
their interpretation are in [`FINDINGS.md`](FINDINGS.md). The per-fault tables with
reproduction commands are in `results/CATALOGUE.md`. In short:

- **Determinism holds:** 288 of 288 restarted-server checks reproduced the baseline token
  for token, and engine-side faults fired at exactly the 32nd token in every trial.
- **No silent truncation in vLLM 0.33.0:** every crash, OOM and kill reached the openai SDK
  as an exception.
- **Blast radius:** a failure through the per-request error channel costs 1 of 8 requests.
  Any other failure costs all 8 and, by default, the server.
- **Stalls and SIGSTOP are invisible:** they only add latency, and no watchdog fires.
- **The one silent-truncation path found in the source** (fault-tolerance aborts) cannot be
  enabled on a single GPU.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/outcomes_dark.png">
  <img alt="Stacked bars: for each of 21 faults, the outcome of its 40 trial requests and whether the server exited. Every crash is a clean error; only F13 has silent damage, at bf16 ties." src="docs/figures/outcomes_light.png">
</picture>

Figures are drawn from `results/*/summary.json` by `scripts/make_figures.py`.

## Why this, next to Faultline

[Faultline](https://faultline-project.github.io/website/) (Liu, Mazurek et al.) is "an
open-source project for discovering, reproducing, and analyzing failures in LLM inference
serving systems". Its first tool, GRIEF ([arXiv 2605.11202](https://arxiv.org/abs/2605.11202)),
fuzzes timed multi-request traces (send / cancel / disconnect / wait) against vLLM and SGLang.
Its threat model is a client with no privileged access, so it injects no process kills, OOMs,
signals or stalls. [R2CC](https://arxiv.org/abs/2512.25059) handles NIC failures in collectives
and leaves GPU, OS and process crashes out of scope.

This harness covers that remaining space. It injects **environmental** faults into the serving
engine, records what the client receives byte for byte, and makes every injection replayable from
a spec file. It reuses GRIEF's ideas where they apply: the first-divergence near-tie rule for
separating corruption from numerical noise, and the ⌈2k/3⌉-of-k rerun quorum.

## Reproduction contract

A spec file (`configs/faults/*.json`) plus the pinned vLLM version (0.33.0), model revision
(Llama-3.1-8B-Instruct @ `0e9e39f2`) and GSM8K commit (`3101c7d5`) determine everything.
Five mechanisms make "same spec, same failure" hold:

1. **Engine-step triggers, not wall-clock.** The in-engine plugin (`src/vfault/plugin.py`, loaded
   through vLLM's `vllm.general_plugins` entry point) fires when request *R* has emitted *K*
   tokens, at the next step boundary. The target is identified by the engine-side request ID,
   which vLLM derives from our `X-Request-Id` header.
2. **One admission step.** `POST /pause?mode=keep`, send all requests, then `POST /resume`. Every
   pass also starts from an empty prefix cache (`POST /reset_prefix_cache`).
3. **Batch-invariant kernels** (`VLLM_BATCH_INVARIANT=1`). Fault-free outputs do not depend on
   batch composition, so any token difference after a fault is caused by the fault. F13 turns
   this off to show the difference it makes.
4. **Measured, not assumed, determinism.** Each experiment runs ≥3 fault-free baselines and
   reports how many requests were bit-identical. After a restart, a fresh server instance must
   reproduce the baseline (cross-instance check).
5. **Client-side triggers kept on purpose** (`ext_*` kinds). For these, the plugin logs the
   engine's token count every step, so the catalogue shows how far ahead the engine was when a
   black-box signal landed. That gap is the reproducibility a wall-clock chaos tool gives up.

## Faults (all implemented with vLLM's own machinery or the OS)

| kind | mechanism |
|---|---|
| `engine_sigkill` / `ext_sigkill_engine` | SIGKILL of the EngineCore process (in-engine at a step boundary / from outside) |
| `ext_sigkill_api` | SIGKILL of the API-server front end |
| `engine_exception` | exception escaping the engine busy loop, where a real kernel or driver error surfaces |
| `cuda_oom_balloon` | real `torch.cuda` allocations fill the device; the OOM that follows comes from the real CUDA caching allocator |
| `ext_gpu_hog` | a separate co-tenant process allocates the GPU's free memory |
| `engine_stall` / `ext_sigstop_engine` | engine loop blocked / process SIGSTOPped, then resumed |
| `preempt_all` / `ext_reset_prefix_cache` | `Scheduler.reset_prefix_cache(reset_running_requests=True)`: vLLM's recompute preemption of every running request |
| `request_error` | the target is put on `encoder_cache_mismatch_reqs`, vLLM's own per-request `FINISHED_ERROR` channel |
| `none` + `trial_server_args` | natural pressure, e.g. `--num-gpu-blocks-override 160` causes a real preemption storm |

There are 21 experiments, each with a hypothesis that cites the vLLM line motivating it; see
`scripts/make_configs.py`.

## What the client sees: labels (`src/vfault/classify.py`)

`CLEAN_ERROR`, `HANG`, `DROPPED`, `EMPTY`, **`TRUNCATED_SILENT`** (a strict prefix of the
baseline, with finish_reason `stop`/`length`/absent: indistinguishable from a short answer),
`TRUNCATED_FLAGGED` (a prefix with a non-OpenAI finish reason such as vLLM's `abort`),
`CORRUPTED`, `NUMERIC_DIVERGENCE` (benign near-tie), `LATENCY_CLIFF`, `OK`.

Every response is judged twice. The **raw view** parses the recorded bytes directly. The **SDK
view** replays the *same bytes* through the official `openai` Python SDK. `silent_to_sdk` marks
damaged responses for which the SDK raised nothing.

Two SDK behaviours are already confirmed by replay tests (`tests/test_classify.py`, openai
1.109.1). They are facts about the SDK, not yet about vLLM under faults:
- A stream whose HTTP body is properly terminated but carries no `[DONE]` raises nothing. The
  application gets the partial text with `finish_reason=None`.
- A connection cut mid-body raises a raw `httpx.RemoteProtocolError` ("incomplete chunked read"),
  not an `openai.APIError` subclass. This holds for a clean FIN and an RST alike: on a real
  socket (`tests/test_client_socket.py`), a killed process cannot produce the silent case above.

## Run it on a Slurm cluster

```bash
# login node, once
export VF_ROOT=/scratch/<project>/$USER/vfault
module load <python >= 3.11>
hf auth login            # account must have accepted the Llama 3.1 license
bash scripts/setup_cluster.sh

# GPU node
sbatch -p <gpu-partition> -A <account> --gres=gpu:h100:1 slurm/smoke.sbatch      # ~20 min
sbatch -p <gpu-partition> -A <account> --gres=gpu:h100:1 slurm/catalogue.sbatch  # ~4-5 h, resumable
```

Re-run a single entry with:

```bash
vfault run configs/faults/F11_preempt_all.json --model $MODEL --data $VF_DATA --out results
vfault report results
```

## Tests

```bash
pip install -e ".[dev]"
VFAULT_VLLM_SRC=<vllm v0.33.0 checkout> pytest -q   # hook tests check plugin.py's assumptions against real source
```

The suite covers the classifier and SDK replay on vLLM-shaped wire data, the injector's trigger
and firing logic, spec and workload determinism, and an AST check of every vLLM internal the
plugin touches.

## Limitations (stated before results; see FINDINGS.md §8 for what the results add)

- **One engine, one GPU, one model.** Multi-GPU (TP/DP) failure modes such as NCCL hangs are not
  covered.
- **The OOM balloon is artificial pressure.** The memory pressure is induced; the allocation
  failure is real, but natural OOMs may hit different code paths. The in-process balloon
  shares vLLM's caching allocator, so F07 cannot leave that cache to vLLM, and its result
  equals F06's by construction. F08, a separate process, is the test of outside pressure.
- **The `request_error` channel stands in for real per-request failures.** It is the channel
  that real KV-load and encoder-cache failures use; we choose which request enters it.
- **The plugin patches internal APIs.** It refuses to run on any vLLM other than 0.33.0 unless
  explicitly overridden.
- **llguidance on RHEL 8.** `llguidance`'s published Linux wheels target glibc ≥ 2.31, and the cluster runs glibc 2.28. On our the cluster venv, an `llguidance` that imports together with vLLM 0.33.0's structured-output module was already installed, so `setup_cluster.sh` keeps any importable 1.7.x. If none is present, `scripts/build_llguidance.sh` builds one offline on a CPU node. vLLM itself is installed with its full, unmodified dependency set.
