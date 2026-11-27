"""Experiment specification: one JSON file fully determines a replayable experiment.

Reproduction contract: (spec file, workload seed, pinned vLLM + model revision) ->
the same requests, the same admission step, and the same fault firing point,
expressed in engine terms (request R has emitted K output tokens) instead of
wall-clock time. Wall-clock triggers are what make failures "only sometimes"
reproducible, so the only wall-clock trigger in this harness is the deliberately
client-side one used to measure how much reproducibility it costs.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

# Faults fired by the in-engine plugin at a step boundary (deterministic point).
ENGINE_KINDS = {
    "engine_sigkill",    # SIGKILL the EngineCore process (worker crash mid-decode)
    "engine_exception",  # raise from the engine busy loop (unhandled step error)
    "cuda_oom_balloon",  # fill free GPU memory so the next allocation is a real CUDA OOM
    "engine_stall",      # block the busy loop for N seconds (descheduling / hang)
    "preempt_all",       # Scheduler.reset_prefix_cache(reset_running_requests=True)
    "request_error",     # vLLM's own per-request FINISHED_ERROR channel, one request only
}
# Faults fired by the harness when the CLIENT has observed K tokens (timing-dependent).
EXTERNAL_KINDS = {
    "ext_sigkill_engine",      # kill -9 EngineCore from outside
    "ext_sigkill_api",         # kill -9 the API-server (front-end) process
    "ext_sigstop_engine",      # SIGSTOP EngineCore for N s, then SIGCONT (OS preemption)
    "ext_gpu_hog",             # a co-tenant process allocates GPU memory on the same device
    "ext_reset_prefix_cache",  # POST /reset_prefix_cache?reset_running_requests=true
}
NATURAL_KIND = "none"  # no injection: the server config itself creates the pressure
ALL_KINDS = ENGINE_KINDS | EXTERNAL_KINDS | {NATURAL_KIND}

# Kinds after which the server is expected (not assumed) to need a restart.
LIKELY_DESTRUCTIVE = {"engine_sigkill", "engine_exception", "cuda_oom_balloon",
                      "ext_sigkill_engine", "ext_sigkill_api", "ext_gpu_hog"}


@dataclass(frozen=True)
class Trigger:
    request_index: int        # index of the target request inside the workload
    after_output_tokens: int  # fire once the target has emitted >= this many tokens


@dataclass(frozen=True)
class Fault:
    kind: str
    trigger: Trigger | None = None
    params: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Workload:
    n_requests: int = 8
    shots: int = 8              # GSM8K train exemplars in front of each question
    max_tokens: int = 256
    stream: bool = True
    seed: int = 0               # selects the GSM8K test questions; same seed = same requests
    admission_barrier: bool = True  # /pause?mode=keep -> send all -> /resume


@dataclass(frozen=True)
class Experiment:
    id: str
    title: str
    hypothesis: str
    fault: Fault
    workload: Workload = Workload()
    server_args: tuple[str, ...] = ()
    server_env: dict[str, str] = field(default_factory=dict)
    # Natural-pressure experiments: the baseline comes from `server_args`, the trials
    # from a server started with these args instead (e.g. a deliberately tiny KV cache).
    trial_server_args: tuple[str, ...] | None = None
    trials: int = 5
    baseline_runs: int = 3
    client_read_timeout_s: float = 120.0
    # After a trial, try a fresh request to measure blast radius over time.
    post_fault_probe: bool = True
    # vLLM fault-tolerance mode only: POST /fault_tolerance/apply {"instruction":"retry"}
    ft_retry_after_s: float | None = None

    def digest(self) -> str:
        """Content hash, so a results row can be tied to the exact spec that made it."""
        blob = json.dumps(asdict(self), sort_keys=True).encode()
        return hashlib.sha256(blob).hexdigest()[:12]


_ID_RE = re.compile(r"^[A-Za-z0-9_]+$")


def load_experiment(path: str | Path) -> Experiment:
    raw = json.loads(Path(path).read_text())
    f = raw["fault"]
    trig = f.get("trigger")
    exp = Experiment(
        id=raw["id"],
        title=raw["title"],
        hypothesis=raw["hypothesis"],
        fault=Fault(
            kind=f["kind"],
            trigger=Trigger(**trig) if trig else None,
            params=dict(f.get("params", {})),
        ),
        workload=Workload(**raw.get("workload", {})),
        server_args=tuple(raw.get("server_args", ())),
        server_env=dict(raw.get("server_env", {})),
        trial_server_args=(tuple(raw["trial_server_args"])
                           if raw.get("trial_server_args") is not None else None),
        trials=int(raw.get("trials", 5)),
        baseline_runs=int(raw.get("baseline_runs", 3)),
        client_read_timeout_s=float(raw.get("client_read_timeout_s", 120.0)),
        post_fault_probe=bool(raw.get("post_fault_probe", True)),
        ft_retry_after_s=raw.get("ft_retry_after_s"),
    )
    validate(exp)
    return exp


def validate(exp: Experiment) -> None:
    if not _ID_RE.match(exp.id):
        raise ValueError(f"experiment id must match {_ID_RE.pattern}: {exp.id!r}")
    k = exp.fault.kind
    if k not in ALL_KINDS:
        raise ValueError(f"unknown fault kind {k!r}; expected one of {sorted(ALL_KINDS)}")
    if k != NATURAL_KIND:
        t = exp.fault.trigger
        if t is None:
            raise ValueError(f"fault kind {k!r} needs a trigger")
        if not 0 <= t.request_index < exp.workload.n_requests:
            raise ValueError("trigger.request_index outside the workload")
        if not 1 <= t.after_output_tokens < exp.workload.max_tokens:
            # A trigger at >= max_tokens could never fire: the request finishes first.
            raise ValueError("trigger.after_output_tokens must be in [1, max_tokens)")
    if exp.trials < 1 or exp.baseline_runs < 2:
        # Two baseline runs is the minimum that can show the baseline is deterministic.
        raise ValueError("need trials >= 1 and baseline_runs >= 2")
    if exp.ft_retry_after_s is not None and "--enable-fault-tolerance" not in exp.server_args:
        raise ValueError("ft_retry_after_s only makes sense with --enable-fault-tolerance")


# ---------------------------------------------------------------- request ids
# The client sends X-Request-Id; vLLM 0.33.0 turns it into the engine-side id
#   "chatcmpl-" + <X-Request-Id> + "-" + 8 hex chars
# (entrypoints/openai/chat_completion/serving.py:321 and v1/engine/input_processor.py:371).
# Encoding phase/run/index in that id is how the plugin finds its target without
# any side channel and without depending on arrival order.

def request_id(exp_id: str, phase: str, run: int, index: int) -> str:
    if phase not in ("b", "t", "p"):  # baseline, trial, post-fault probe
        raise ValueError(phase)
    return f"vf-{exp_id}-{phase}{run}-r{index}"


ENGINE_ID_RE = re.compile(
    r"^chatcmpl-vf-(?P<exp>[A-Za-z0-9_]+)-(?P<phase>[btp])(?P<run>\d+)-r(?P<idx>\d+)-[0-9a-f]+$"
)


def parse_engine_id(engine_req_id: str) -> tuple[str, str, int, int] | None:
    m = ENGINE_ID_RE.match(engine_req_id)
    if not m:
        return None
    return m["exp"], m["phase"], int(m["run"]), int(m["idx"])
