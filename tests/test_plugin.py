"""Trigger and firing logic of the in-engine injector, on a stand-in scheduler.

The stand-in has exactly the attributes plugin.py touches on vLLM's Scheduler
(requests, running, waiting, reset_prefix_cache, encoder_cache_mismatch_reqs);
test_vllm_hooks.py checks that the real Scheduler has them.
"""

import json
from types import SimpleNamespace

import pytest

from vfault.plugin import _EventLog, _Injector


class FakeReq:
    def __init__(self, rid):
        self.request_id, self.num_output_tokens = rid, 0
        self.num_computed_tokens, self.num_preemptions, self.status = 0, 0, "RUNNING"


class FakeSched:
    def __init__(self, ids):
        self.requests = {i: FakeReq(i) for i in ids}
        self.running = list(self.requests.values())
        self.waiting = []
        self.encoder_cache_mismatch_reqs = set()
        self.reset_calls = []

    def reset_prefix_cache(self, reset_running_requests=False, reset_connector=False):
        self.reset_calls.append(reset_running_requests)
        self.waiting, self.running = self.running, []
        return True

    def step(self, n=1):
        for r in self.requests.values():
            r.num_output_tokens += n


def eid(phase, run, idx):
    return f"chatcmpl-vf-EXP-{phase}{run}-r{idx}-0123abcd"


@pytest.fixture
def log(tmp_path):
    return _EventLog(str(tmp_path / "ev.jsonl")), tmp_path / "ev.jsonl"


def events(path):
    return [json.loads(l) for l in path.read_text().splitlines()]


def make(kind, log, k=3, idx=1, **params):
    return _Injector({"kind": kind, "exp_id": "EXP", "request_index": idx,
                      "after_output_tokens": k, "params": params}, log)


def test_arms_at_k_and_fires_at_next_schedule_once(log):
    lg, path = log
    s = FakeSched([eid("t", 0, i) for i in range(3)])
    inj = make("request_error", lg)
    for _ in range(2):
        s.step(); inj.after_step(s); inj.before_schedule(s)
    assert not s.encoder_cache_mismatch_reqs          # 2 tokens < k=3
    s.step(); inj.after_step(s)
    assert not s.encoder_cache_mismatch_reqs          # armed, not yet fired
    inj.before_schedule(s)
    assert s.encoder_cache_mismatch_reqs == {eid("t", 0, 1)}  # only the target
    s.step(); inj.after_step(s); inj.before_schedule(s)
    assert len([e for e in events(path) if e["event"] == "fire"]) == 1
    fire = next(e for e in events(path) if e["event"] == "fire")
    assert fire["n_out"] == 3 and fire["run"] == 0
    armed = next(e for e in events(path) if e["event"] == "armed")
    assert len(armed["batch"]) == 3                     # blast-radius snapshot


def test_baseline_and_probe_requests_never_trigger(log):
    lg, _ = log
    s = FakeSched([eid("b", 0, 1), eid("p", 0, 1)])
    inj = make("request_error", lg, k=1)
    for _ in range(5):
        s.step(); inj.after_step(s); inj.before_schedule(s)
    assert not s.encoder_cache_mismatch_reqs


def test_other_experiment_ids_are_ignored(log):
    lg, _ = log
    s = FakeSched(["chatcmpl-vf-OTHER-t0-r1-0123abcd", "chatcmpl-unrelated"])
    inj = make("request_error", lg, k=1)
    s.step(); inj.after_step(s); inj.before_schedule(s)
    assert not s.encoder_cache_mismatch_reqs


def test_fires_again_for_each_new_trial_run(log):
    lg, _ = log
    inj = make("preempt_all", lg, k=1)
    for run in range(3):
        s = FakeSched([eid("t", run, 1)])
        s.step(); inj.after_step(s); inj.before_schedule(s)
        assert s.reset_calls == [True]
    assert inj.fired_runs == {0, 1, 2}


def test_engine_exception_raises_from_schedule(log):
    lg, _ = log
    s = FakeSched([eid("t", 0, 1)])
    inj = make("engine_exception", lg, k=1)
    s.step(); inj.after_step(s)
    with pytest.raises(RuntimeError, match="injected"):
        inj.before_schedule(s)


def test_stall_blocks_for_the_configured_time(log, monkeypatch):
    lg, path = log
    slept = []
    monkeypatch.setattr("vfault.plugin.time.sleep", slept.append)
    s = FakeSched([eid("t", 0, 1)])
    inj = make("engine_stall", lg, k=1, seconds=7)
    s.step(); inj.after_step(s); inj.before_schedule(s)
    assert slept == [7.0]
    assert any(e["event"] == "stall_done" for e in events(path))


def test_sigkill_targets_own_pid(log, monkeypatch):
    lg, path = log
    calls = []
    monkeypatch.setattr("vfault.plugin.os.kill", lambda pid, sig: calls.append((pid, sig)))
    import os, signal
    s = FakeSched([eid("t", 0, 1)])
    inj = make("engine_sigkill", lg, k=1)
    s.step(); inj.after_step(s); inj.before_schedule(s)
    assert calls == [(os.getpid(), signal.SIGKILL)]
    # The fire event is on disk *before* the kill, so the record survives the crash.
    assert events(path)[-1]["event"] == "fire"


def test_external_kinds_only_observe(log):
    lg, path = log
    s = FakeSched([eid("t", 0, 1)])
    inj = _Injector({"kind": "ext_sigkill_engine", "exp_id": "EXP", "request_index": 1,
                     "after_output_tokens": 1, "params": {}, "observe": True}, lg)
    for _ in range(3):
        s.step(); inj.after_step(s); inj.before_schedule(s)
    ev = events(path)
    assert [e["n_out"] for e in ev if e["event"] == "observe"] == [1, 2, 3]
    assert not any(e["event"] in ("armed", "fire") for e in ev)
