"""In-engine fault injector, loaded by vLLM through the `vllm.general_plugins` entry point.

Where it hooks (all verified against vLLM 0.33.0 source):
  * Scheduler.update_from_output -- runs once per engine step, after the model
    output is applied (v1/core/sched/scheduler.py:2259). We only *observe* here:
    when the target request's num_output_tokens reaches K, the fault is armed.
  * Scheduler.schedule -- the start of the next step. Armed faults fire here, so
    the step that produced token K has already been handed to the output queue,
    i.e. the fault lands on a step boundary, the same boundary on every replay.

Single-GPU serving uses the "uni" executor (config/parallel.py:1099), so the model
runner lives in the EngineCore process and a CUDA allocation made here competes
with vLLM's own allocations in the same CUDA context.

Every fault is implemented by calling into vLLM's own machinery or the OS, not by
faking an outcome:
  engine_sigkill   -> os.kill(self, SIGKILL): the kernel kills the process.
  engine_exception -> an exception escapes the busy loop, exactly where a real
                      kernel or driver error would surface.
  cuda_oom_balloon -> real torch.cuda allocations until the device is full; any
                      OOM that follows is raised by the real CUDA caching allocator.
  engine_stall     -> the busy loop thread blocks (the same symptom as the
                      EngineCore descheduling GRIEF observed with eBPF).
  preempt_all      -> Scheduler.reset_prefix_cache(reset_running_requests=True):
                      vLLM's own recompute-preemption path for every running request.
  request_error    -> adds the target to Scheduler.encoder_cache_mismatch_reqs,
                      which update_from_output finishes as FINISHED_ERROR and emits
                      to the client (scheduler.py:2552-2577): vLLM's own isolated
                      per-request failure channel.
"""

from __future__ import annotations

import json
import os
import signal
import threading
import time
from typing import Any

from vfault.spec import parse_engine_id

_PATCHED = False
_LOCK = threading.Lock()


class _EventLog:
    """Append-only JSONL. fsync on every line: the next action may be SIGKILL."""

    def __init__(self, path: str):
        self._fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)

    def write(self, event: str, **fields: Any) -> None:
        rec = {"t": time.time(), "mono": time.monotonic(), "pid": os.getpid(),
               "event": event, **fields}
        os.write(self._fd, (json.dumps(rec, default=str) + "\n").encode())
        os.fsync(self._fd)


class _Injector:
    def __init__(self, spec: dict, log: _EventLog):
        self.kind: str = spec["kind"]
        self.exp_id: str = spec["exp_id"]
        self.target_idx: int | None = spec.get("request_index")
        self.k: int | None = spec.get("after_output_tokens")
        self.params: dict = spec.get("params", {})
        self.observe: bool = bool(spec.get("observe", False))
        self.log = log
        self.fired_runs: set[int] = set()
        self.armed: tuple[int, str] | None = None  # (trial run, engine request id)
        self.step = 0
        self.balloon: list[Any] = []
        self.balloon_release_step: int | None = None

    # ---- observation, end of every step -----------------------------------
    def after_step(self, sched) -> None:
        self.step += 1
        if self.balloon and self.balloon_release_step is not None \
                and self.step >= self.balloon_release_step:
            self._release_balloon(sched)
        if self.target_idx is None:
            return
        for req_id, req in sched.requests.items():
            parsed = parse_engine_id(req_id)
            if parsed is None:
                continue
            exp, phase, run, idx = parsed
            if exp != self.exp_id or phase != "t" or idx != self.target_idx:
                continue
            n_out = req.num_output_tokens
            if self.observe:
                self.log.write("observe", step=self.step, req=req_id, run=run,
                               n_out=n_out, status=str(req.status))
            if self.kind.startswith("ext_") or self.kind == "none":
                continue  # external faults are fired by the harness, not here
            if run in self.fired_runs or self.armed is not None:
                continue
            if n_out >= self.k:
                self.armed = (run, req_id)
                self.log.write("armed", step=self.step, req=req_id, run=run, n_out=n_out,
                               batch=self._batch_state(sched))

    # ---- action, start of the next step ------------------------------------
    def before_schedule(self, sched) -> None:
        if self.armed is None:
            return
        run, req_id = self.armed
        self.armed = None
        self.fired_runs.add(run)
        req = sched.requests.get(req_id)
        n_out = req.num_output_tokens if req is not None else None
        self.log.write("fire", kind=self.kind, step=self.step, req=req_id, run=run,
                       n_out=n_out, params=self.params)
        getattr(self, "_do_" + self.kind)(sched, req_id)

    # ---- the faults ---------------------------------------------------------
    def _do_engine_sigkill(self, sched, req_id):
        os.kill(os.getpid(), signal.SIGKILL)

    def _do_engine_exception(self, sched, req_id):
        raise RuntimeError(f"[vfault] injected engine-step exception at step {self.step}")

    def _do_engine_stall(self, sched, req_id):
        seconds = float(self.params.get("seconds", 10.0))
        time.sleep(seconds)
        self.log.write("stall_done", step=self.step, seconds=seconds)

    def _do_preempt_all(self, sched, req_id):
        n_running = len(sched.running)
        ok = sched.reset_prefix_cache(reset_running_requests=True)
        self.log.write("preempt_all_done", step=self.step, running_before=n_running,
                       reset_successful=ok, running_after=len(sched.running),
                       waiting_after=len(sched.waiting))

    def _do_request_error(self, sched, req_id):
        sched.encoder_cache_mismatch_reqs.add(req_id)

    def _do_cuda_oom_balloon(self, sched, req_id):
        import torch

        # empty_cache=True first returns the caching allocator's free-but-reserved blocks
        # to the device, so the balloon can take them: the next activation that needs a
        # fresh segment then hits a real cudaMalloc failure. empty_cache=False does NOT
        # leave those blocks to vLLM: the balloon allocates through the same caching
        # allocator and takes cached free blocks first (catalogue job 24370178: F07 equals
        # F06). Outside pressure is modelled by the ext_gpu_hog co-tenant (F08) instead.
        if self.params.get("empty_cache", True):
            torch.cuda.empty_cache()
        # Leave `leave_mib` free; 0 means "take everything the allocator can get".
        leave = int(self.params.get("leave_mib", 0)) * (1 << 20)
        chunk = 256 << 20
        free0, total = torch.cuda.mem_get_info()
        grabbed = 0
        while chunk >= (2 << 20):
            free, _ = torch.cuda.mem_get_info()
            if free - chunk < leave:
                chunk //= 2
                continue
            try:
                self.balloon.append(torch.empty(chunk, dtype=torch.uint8, device="cuda"))
                grabbed += chunk
            except torch.OutOfMemoryError:
                chunk //= 2
        free1, _ = torch.cuda.mem_get_info()
        hold = int(self.params.get("hold_steps", -1))
        self.balloon_release_step = None if hold < 0 else self.step + hold
        self.log.write("balloon_inflated", step=self.step, free_before=free0,
                       free_after=free1, grabbed=grabbed, total=total,
                       release_step=self.balloon_release_step)

    def _release_balloon(self, sched):
        import torch

        self.balloon.clear()
        torch.cuda.empty_cache()
        self.log.write("balloon_released", step=self.step,
                       free_after=torch.cuda.mem_get_info()[0])
        self.balloon_release_step = None

    # ---- helpers ------------------------------------------------------------
    @staticmethod
    def _batch_state(sched) -> list[dict]:
        """Who else is in flight at the firing point: the fault's blast radius."""
        out = []
        for rid, r in sched.requests.items():
            out.append({"req": rid, "status": str(r.status), "n_out": r.num_output_tokens,
                        "n_computed": r.num_computed_tokens,
                        "preemptions": r.num_preemptions})
        return out


def register() -> None:
    """vLLM calls this in every process. Inert unless VFAULT_SPEC is set."""
    global _PATCHED
    spec_path = os.environ.get("VFAULT_SPEC")
    if not spec_path:
        return
    with _LOCK:
        if _PATCHED:
            return
        _PATCHED = True

    import vllm
    from vfault import VLLM_PINNED

    if vllm.__version__ != VLLM_PINNED and os.environ.get("VFAULT_ALLOW_VERSION_MISMATCH") != "1":
        raise RuntimeError(f"vfault hooks were verified on vLLM {VLLM_PINNED}, "
                           f"found {vllm.__version__}; set VFAULT_ALLOW_VERSION_MISMATCH=1 "
                           "only after re-checking plugin.py against that version")

    from vllm.v1.core.sched.scheduler import Scheduler

    spec = json.loads(open(spec_path).read())
    log = _EventLog(os.environ["VFAULT_EVENTS"])
    state: dict[str, _Injector] = {}

    orig_init = Scheduler.__init__
    orig_schedule = Scheduler.schedule
    orig_update = Scheduler.update_from_output

    def __init__(self, *a, **kw):
        orig_init(self, *a, **kw)
        # Only the EngineCore process ever builds a Scheduler, so this pid is the
        # one the external injectors must signal.
        inj = _Injector(spec, log)
        state["inj"] = inj
        pc = self.vllm_config.parallel_config
        log.write("scheduler_init", scheduler_cls=type(self).__name__,
                  executor=str(pc.distributed_executor_backend),
                  batch_invariant=os.environ.get("VLLM_BATCH_INVARIANT", "0"),
                  vllm_version=vllm.__version__, spec=spec)

    def schedule(self, *a, **kw):
        inj = state.get("inj")
        if inj is not None:
            inj.before_schedule(self)
        return orig_schedule(self, *a, **kw)

    def update_from_output(self, *a, **kw):
        out = orig_update(self, *a, **kw)
        inj = state.get("inj")
        if inj is not None:
            inj.after_step(self)
        return out

    Scheduler.__init__ = __init__
    Scheduler.schedule = schedule
    Scheduler.update_from_output = update_from_output
