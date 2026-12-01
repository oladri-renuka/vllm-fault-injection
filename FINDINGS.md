# Findings: what an HTTP client sees when vLLM 0.33.0 fails mid-request

All numbers come from catalogue job 24370178 on a Slurm GPU cluster, plus rerun job 24374477 for
F05, F08 and N01. The setup was one NVIDIA H100 80GB (driver 595.71.05), vLLM 0.33.0 and
Llama-3.1-8B-Instruct @0e9e39f2. The workload is 8 GSM8K requests (8-shot, greedy, max 256
tokens) per trial, with 5 trials per fault. Each fault fires on request 3 once it has 32
output tokens, unless an entry says otherwise. The per-fault tables and reproduction
commands are in `results/CATALOGUE.md`. The labels are defined in `src/vfault/classify.py`.

## 1. Reproduction: measured, not assumed

- **Baselines are bit-identical.** In every experiment, all 8 baseline requests produced
  identical token sequences across 3 baseline runs.
- **Restarted servers reproduce the baseline.** Every crash experiment restarts the server
  before each of trials 2–5 and re-checks the baseline. All 36 restarts (9 experiments × 4)
  reproduced all 8 requests token for token: 288 of 288.
- **Engine-side triggers fire at the exact token.** In all 5 trials of every
  engine-triggered fault, the target had exactly 32 output tokens when the fault fired (F19:
  exactly 1).
- **Client-side triggers race the engine, as predicted.** These are external signals,
  HTTP calls and a GPU co-tenant. The client fired at 32 seen tokens every time, but the
  token count at failure varied (F17: 35, 32, 32, 32, 41). So their "labels + token counts"
  reproducibility is lower: F17 3/5, F18 4/5. Their labels still reproduced 5/5.
- **Outcome labels reproduced in 5/5 trials** for 17 of the 20 experiments that ran (F05
  was refused at startup). In all three exceptions the tokens were identical in every trial,
  and only the latency label varied: F12 and F13 3/5 (see §4), F08 4/5 (see §5).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/reproducibility_dark.png">
  <img alt="Dot plot: trials (of 5) reproducing the modal outcome per fault; 5/5 except F08, F12, F13 (latency label only) and F17, F18 (token count at a client-side kill)." src="docs/figures/reproducibility_light.png">
</picture>

## 2. Headline: no silent truncation; every crash is loud

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/outcomes_dark.png">
  <img alt="Stacked bars: for each of 21 faults, the outcome of its 40 trial requests and whether the server exited. Every crash is a clean error; only F13 has silent damage, at bf16 ties." src="docs/figures/outcomes_light.png">
</picture>

The question was when damage reaches a client looking like success. Across all 20
experiments that ran, the openai SDK, replaying the exact recorded bytes, raised an
exception for **every** request that a crash, kill or error cut short. No response was
truncated while ending with a normal `finish_reason`. The SDK accepted only 10 of the 800
trial responses as success despite their tokens differing from the baseline. All 10 are in
F13, at tokens tied at bf16 precision (§4).

| Fault | Requests failed | Client sees | Server afterwards |
|---|---|---|---|
| EngineCore SIGKILL, stream (F01) / non-stream (F02) | 8 of 8 | `{"error"}` chunk then `[DONE]` → `APIError` / HTTP 500 → `InternalServerError` | API server exits; next request: connection refused |
| Same with `VLLM_KEEP_ALIVE_ON_ENGINE_DEATH=1` (F03) | 8 of 8 | `APIError` | API server stays up, but every later request fails (CLEAN_ERROR) |
| Unhandled exception in the engine step (F04) | 8 of 8 | `APIError` | exits |
| Real CUDA OOM mid-decode (F06, F07) | 8 of 8 | `APIError` | exits |
| Real CUDA OOM during long-context prefill (F19) | 8 of 8 | `APIError` (none got an empty 200) | exits |
| External SIGKILL of EngineCore (F17) | 8 of 8 | `APIError` | exits |
| External SIGKILL of the API server (F18) | 8 of 8 | stream cut → `APIConnectionError` (DROPPED) | gone |
| Per-request error channel (F15 stream, F16 non-stream) | **1 of 8** | target: `APIError` / `InternalServerError`; others OK, bit-identical | stays up, healthy |

**Blast radius is the main operational fact.** One bad request costs one request when the
failure goes through vLLM's per-request error channel (F15/F16). It costs the whole batch,
and in the default configuration the whole server, when the failure is anything else.
Of the 40 requests per whole-batch-crash experiment, 35 lost an answer that the baseline got
right (the other 5 were the target, whose baseline answer was already wrong).

## 3. Faults that only cost time (no error, identical tokens)

- **10 s stall inside the engine loop (F09) and a 30 s SIGSTOP of EngineCore (F10):** every
  request completes with tokens identical to the baseline, labelled LATENCY_CLIFF. vLLM 0.33.0
  has no watchdog that notices a stopped or stalled engine: the liveness monitor only checks
  for process death. A client without its own deadline waits for as long as the engine stays
  stopped.
- **Every running request preempted, KV dropped, with batch invariance (F11 async scheduling,
  F14 through the HTTP endpoint):** OK, bit-identical in 5 of 5 trials. Recompute preemption is
  exact under `VLLM_BATCH_INVARIANT=1`.

## 4. Preemption without batch invariance (F13): outputs change only at bf16-tied tokens

With `VLLM_BATCH_INVARIANT=0`, preempting all requests changes the output of 5 of the 8
requests, deterministically: the same requests diverge at the same token in all 5 trials.

| request | first diverging token | logprob advantage of the new token | answer still correct |
|---|---|---|---|
| 1 | 45 | 0.125 | yes |
| 2 | 38 | 0.0 | yes |
| 4 | 75 | 0.0 | yes |
| 5 | 96 | 0.125 | yes |
| 7 | 59 | 0.0 | yes |

The classifier labels requests 1 and 5 as CORRUPTED, which gives the 10 of 40 "damaged but
silent" in the table, because the advantage of 0.125 is above the near-tie threshold of 0.1
nats. But 0.125 = 2⁻³ is exactly one bf16 step for logits in [16, 32). Two logprobs from the
same distribution differ by the difference of their logits. So a gap of 0.125 means the two
tokens were one rounding step apart: a tie at the precision the model computes in. Advantages
of exactly 0.0 are exact ties.

**Conclusion:** turning batch invariance off makes preemption change outputs at tokens that
are tied at bf16 precision. No answer changed. We report the classifier's label at the
preregistered threshold (0.1) unchanged, and note that a threshold of one bf16 step would
relabel both requests as NUMERIC_DIVERGENCE. The threshold was not tuned after the fact.

**F12 (sync scheduling) and F13 latency labels.** Tokens were identical across all 5 trials;
only OK vs LATENCY_CLIFF varied (3/5 agree). The cause: the recompute pause after a preempt-all
ranged from 0.26 s to 2.74 s across trials. That range straddles the 1 s gap threshold, since
the largest gap in the baseline streams is under 5 ms. Recompute latency varies; the outputs
do not.

## 5. Memory pressure

- **What kills vLLM (F06/F07 traceback, `server.i0.log`).** Every OOM was a 20 MiB request
  from `matmul_persistent` (`model_executor/determinism/batch_invariant.py:298`). That is the
  batch-invariant matmul behind the LM head, called from `compute_logits`, which runs outside
  CUDA graphs and allocates a fresh output each step. vLLM leaves 6.84 GB of the H100 free.
  Once something holds that memory, the next decode step fails and the engine dies.
- **F07 does not test what its hypothesis claims, and the cause is the harness, not vLLM.**
  The balloon runs inside the EngineCore process, so it allocates through vLLM's own PyTorch
  caching allocator. Without `empty_cache()` it consumes vLLM's cached free blocks first. So
  "leave the allocator cache to vLLM" cannot be modelled from inside the process, and F07's
  result is identical to F06's by construction. F08, which uses a separate process, is the
  real test of that hypothesis.
- **External co-tenant (F08, rerun 24374477): vLLM survives.** A separate process took
  **5.84 GiB** of the GPU in every trial: all the memory vLLM left free, minus the
  co-tenant's own CUDA context. It held that memory for 30 s while vLLM was decoding. All
  40 requests completed with tokens identical to the baseline, and the server stayed
  healthy. This confirms the hypothesis that F07 could not test. vLLM's caching allocator
  already holds the blocks its per-step allocations reuse, so taking the device's free memory
  from outside does not trigger the `batch_invariant.py:298` OOM. That OOM needs the cache
  to be released first (F06). Trials 1–4 were OK. Trial 5 was LATENCY_CLIFF: identical
  tokens, about 9 s slower end to end, with a largest gap of 1.94 s. Its cause is not
  established from the recorded data.
  The first run of F08 (job 24370178) is not used: it recorded a torch warning instead of
  the co-tenant's allocation report, which is fixed in `external.py`.

## 6. Configurations vLLM refuses

- **`--enable-fault-tolerance` on a single GPU (F05):** startup fails with `data_parallel_external_lb
  can only be set when data_parallel_size > 1`. Fault-tolerance mode requires external-LB data
  parallelism, so it cannot be enabled on a single-GPU deployment. Its predicted behaviour
  (aborted streams ending with `finish_reason="abort"` and `[DONE]`, i.e. TRUNCATED_FLAGGED)
  is the one silent-truncation path this study identified in the source. Testing it needs
  ≥ 2 GPUs.
- **N01 (natural KV pressure): the configuration did not create pressure, so its hypothesis
  is untested.** The first run was refused at startup because a 160-block cache cannot hold
  one 8192-token request. That was our configuration error. With `--max-model-len 2544`
  (vLLM's own estimate), rerun 24374477 started and served all 40 requests OK, with baseline
  latency. No vLLM counter with "preempt" in its name changed in any trial. With the shared
  8-shot prefix and staggered finishes, the 8 requests evidently fit in about 2,544 tokens
  of KV. A smaller cache, with `--max-model-len` lowered to match, is the next step.

## 7. Infrastructure findings (from getting this to run)

- **vLLM 0.33.0 crashes at startup on GPU nodes without `nvcc`.** The FlashInfer top-k/top-p
  sampler is on by default (`envs.py:887-891`). Its support check
  (`topk_topp_sampler.py:69-100`) tests only the GPU architecture, then the JIT build calls
  `/usr/local/cuda/bin/nvcc`. Workaround: `VLLM_USE_FLASHINFER_SAMPLER=0` (smoke job 24365221).
  With greedy decoding this cannot change any token.
- **Importing vLLM from Lustre scratch took 16.5 min** (job 24361179), which exceeded the
  server-ready limit. Unpacking the runtime to node-local disk (`scripts/stage_runtime.sh`)
  cut staging to 16 s and server startup to about 4 min, or 1m13s with a warm compile cache.

## 8. Limits of these results

- One model, one GPU, one engine; no tensor or data parallelism, so no NCCL faults and no
  fault-tolerance mode.
- Memory pressure is induced. The failing allocation is real, but its location
  (`batch_invariant.py:298`) depends on `VLLM_BATCH_INVARIANT=1`, which this study turns on
  for determinism. A deployment without it may fail at a different allocation.
- 8 requests × 5 trials per fault. The labels are deterministic, so more trials would add
  little. More workloads (longer outputs, other models) would add more.
