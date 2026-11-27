"""Run one experiment: baseline runs, then fault trials, each one recorded and classified.

Outputs in <out>/<exp_id>/:
  meta.json            versions, GPU, spec digest, server command
  requests.jsonl       one row per request (baseline, trial, probe): label + evidence
  recordings.jsonl     raw wire bytes per request (base64), enough to re-classify offline
  trials.jsonl         one row per trial: firing point, server fate, label counts
  summary.json         determinism of the baseline, reproducibility of the outcome
  engine_events.i*.jsonl, server.i*.log, plugin_spec.i*.json
"""

from __future__ import annotations

import asyncio
import json
import math
import subprocess
import time
from collections import Counter
from dataclasses import asdict
from importlib import metadata
from pathlib import Path

import httpx

from vfault import VLLM_PINNED, __version__
from vfault import classify as C
from vfault import progress as P
from vfault import server as S
from vfault import workload as W
from vfault.client import parse, request_body, sdk_view, send
from vfault.external import ExternalInjector, engine_observed_tokens_at
from vfault.spec import ENGINE_KINDS, EXTERNAL_KINDS, Experiment, request_id

BARRIER_POLL_S = 5.0     # how long to look for all N requests in vllm:num_requests_waiting
BARRIER_SETTLE_S = 3.0   # fallback wait when the gauge is not updated while paused
EXIT_WATCH_S = 20.0      # how long to watch for the API server exiting after a trial


class Runner:
    def __init__(self, exp: Experiment, model: str, data_dir: str, out_root: str,
                 port: int, allow_version_mismatch: bool = False):
        self.exp, self.model, self.port = exp, model, port
        self.dir = Path(out_root) / exp.id
        self.dir.mkdir(parents=True, exist_ok=True)
        vllm_v = metadata.version("vllm")
        if vllm_v != VLLM_PINNED and not allow_version_mismatch:
            raise SystemExit(f"installed vllm {vllm_v} != pinned {VLLM_PINNED}")
        self.items = W.build(data_dir, exp.workload.n_requests, exp.workload.shots,
                             exp.workload.seed)
        t = exp.fault.trigger
        self.plugin_spec = {"kind": exp.fault.kind, "exp_id": exp.id,
                            "request_index": t.request_index if t else None,
                            "after_output_tokens": t.after_output_tokens if t else None,
                            "params": exp.fault.params,
                            # External kinds: log the target's server-side token count
                            # every step, to measure client-trigger lag afterwards.
                            "observe": exp.fault.kind in EXTERNAL_KINDS}
        self.env = dict(exp.server_env)
        if allow_version_mismatch:
            self.env["VFAULT_ALLOW_VERSION_MISMATCH"] = "1"
        self.instance = -1
        self.args_for_trials: tuple[str, ...] | None = None  # set after baseline if needed
        self.srv: S.ServerInstance | None = None
        self.refs: dict[int, C.Reference] = {}
        self._fh = {n: open(self.dir / f"{n}.jsonl", "a") for n in
                    ("requests", "recordings", "trials")}
        self._write_meta(vllm_v)

    # ------------------------------------------------------------------ plumbing
    def _emit(self, stream: str, row: dict) -> None:
        self._fh[stream].write(json.dumps(row, default=str) + "\n")
        self._fh[stream].flush()

    def _write_meta(self, vllm_v: str) -> None:
        try:
            gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                                  "--format=csv,noheader"], capture_output=True, text=True,
                                 timeout=20).stdout.strip()
        except (OSError, subprocess.TimeoutExpired):
            gpu = None
        import openai
        meta = {"vfault": __version__, "vllm": vllm_v, "openai_sdk": openai.__version__,
                "httpx": httpx.__version__, "gpu": gpu, "model": self.model,
                "spec": asdict(self.exp), "spec_digest": self.exp.digest(),
                "gsm8k_commit": W.GSM8K_COMMIT,
                "items": [{"index": i.index, "test_row": i.test_row, "gold": i.gold,
                           "prompt_chars": len(i.prompt)} for i in self.items],
                "started": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
        (self.dir / "meta.json").write_text(json.dumps(meta, indent=2, default=str))

    def _start(self) -> None:
        self.instance += 1
        self.srv = S.start(self.model, self.port, self.args_for_trials or self.exp.server_args,
                           self.env, self.plugin_spec, self.dir, self.instance)

    def _ensure_server(self) -> bool:
        """Restart if the last trial left the server dead or unhealthy. True if restarted."""
        if self.srv is not None and self.srv.alive() and S.health(self.srv) == 200:
            return False
        if self.srv is not None:
            P.log(f"server is {'unhealthy' if self.srv.alive() else 'dead'} after the last "
                  "trial; restarting")
            S.stop(self.srv)
        self._start()
        return True

    # ------------------------------------------------------------------ one workload pass
    async def _pass(self, phase: str, run: int, items: list[W.Item],
                    ext: ExternalInjector | None = None) -> tuple[list, dict]:
        srv, wl = self.srv, self.exp.workload
        info: dict = {"barrier": None}
        timeout = httpx.Timeout(connect=10.0, read=self.exp.client_read_timeout_s,
                                write=30.0, pool=30.0)
        limits = httpx.Limits(max_connections=len(items) + 4)
        trig = self.exp.fault.trigger
        on_tokens = None
        if ext is not None:
            def on_tokens(idx: int, n: int) -> None:
                if idx == trig.request_index:
                    ext.maybe_fire(n, trig.after_output_tokens)

        async with httpx.AsyncClient(timeout=timeout, limits=limits) as client:
            # Cold start for every pass: no prefix-cache hits carried over from earlier runs.
            r = await client.post(srv.base + "/reset_prefix_cache")
            info["prefix_reset"] = r.status_code
            barrier = False
            if wl.admission_barrier and len(items) > 1:
                r = await client.post(srv.base + "/pause", params={"mode": "keep"})
                barrier = r.status_code == 200
                info["pause_status"] = r.status_code
            url = srv.base + "/v1/chat/completions"
            tasks = [asyncio.create_task(send(
                client, url, request_id(self.exp.id, phase, run, it.index), it.index,
                request_body(it.prompt, wl.max_tokens, wl.stream, wl.seed), on_tokens))
                for it in items]
            if barrier:
                info["barrier"] = await self._await_queued(client, len(items))
                r = await client.post(srv.base + "/resume")
                info["resume_status"] = r.status_code
            # Wall-clock cap: every request may use the full read timeout once.
            done, pending = await asyncio.wait(tasks, timeout=self.exp.client_read_timeout_s * 3)
            for p in pending:
                p.cancel()
            recs = [await t for t in tasks]
        return recs, info

    async def _await_queued(self, client: httpx.AsyncClient, n: int) -> str:
        t0 = time.monotonic()
        while time.monotonic() - t0 < BARRIER_POLL_S:
            try:
                text = (await client.get(self.srv.base + "/metrics", timeout=2.0)).text
                waiting = sum(float(l.rpartition(" ")[2]) for l in text.splitlines()
                              if l.startswith("vllm:num_requests_waiting{"))
                if waiting >= n:
                    return f"confirmed:{int(waiting)}"
            except (httpx.HTTPError, ValueError):
                pass
            await asyncio.sleep(0.05)
        await asyncio.sleep(BARRIER_SETTLE_S)
        return "settle_timeout"

    def _record(self, phase: str, run: int, recs, info: dict) -> list:
        parsed = []
        for rec in recs:
            p = parse(rec)
            parsed.append(p)
            self._emit("recordings", {"phase": phase, "run": run, "instance": self.instance,
                                      **rec.to_json()})
        return parsed

    # ------------------------------------------------------------------ phases
    def baseline(self) -> None:
        runs: dict[int, list] = {i.index: [] for i in self.items}
        B = self.exp.baseline_runs
        for b in range(B):
            P.log(f"baseline {b + 1}/{B}: sending {len(self.items)} requests (no fault)")
            t0 = time.monotonic()
            recs, info = asyncio.run(self._pass("b", b, self.items))
            ok = 0
            for rec, p in zip(recs, self._record("b", b, recs, info)):
                runs[rec.index].append(p)
                ok += p.status == 200 and not p.transport_error and not p.error_events
                self._emit("requests", {"phase": "b", "run": b, "instance": self.instance,
                                        "index": rec.index, "barrier": info["barrier"],
                                        "status": p.status, "n_tokens": len(p.tokens),
                                        "finish_reason": p.finish_reason,
                                        "transport_error": p.transport_error,
                                        "e2e": p.e2e, "ttft": p.ttft})
            P.log(f"baseline {b + 1}/{B}: {ok}/{len(recs)} succeeded in "
                  f"{P.fmt_s(time.monotonic() - t0)} (barrier: {info['barrier']})")
        for it in self.items:
            self.refs[it.index] = C.build_reference(runs[it.index], it.gold)
        det = sum(r.deterministic for r in self.refs.values())
        correct = sum(bool(r.correct) for r in self.refs.values())
        P.log(f"baseline: {det}/{len(self.refs)} requests bit-identical across {B} runs; "
              f"{correct}/{len(self.refs)} GSM8K answers correct")
        bad = [i for i, r in self.refs.items() if any(
            (p.status != 200 or p.transport_error or p.error_events) for p in runs[i])]
        if bad:
            raise RuntimeError(f"baseline itself failed for indices {bad}; no fault was "
                               "injected, so the experiment config is wrong")
        trig = self.exp.fault.trigger
        if trig is not None:
            n = len(self.refs[trig.request_index].tokens)
            if n <= trig.after_output_tokens:
                raise RuntimeError(
                    f"trigger unreachable: target request {trig.request_index} only produces "
                    f"{n} tokens fault-free, trigger is after {trig.after_output_tokens}")
        if self.exp.trial_server_args is not None:
            # Natural-pressure experiment: trials run on a differently configured server.
            S.stop(self.srv)
            self.srv = None
            self.args_for_trials = self.exp.trial_server_args

    def cross_instance_check(self) -> dict:
        """Does a fresh server instance reproduce the baseline tokens exactly?"""
        run = 1000 + self.instance
        recs, info = asyncio.run(self._pass("b", run, self.items))
        same = 0
        for rec, p in zip(recs, self._record("b", run, recs, info)):
            same += p.tokens == self.refs[rec.index].tokens
        P.log(f"cross-instance check on instance {self.instance}: {same}/{len(recs)} requests "
              "reproduce the baseline tokens exactly")
        return {"instance": self.instance, "identical": same, "of": len(recs)}

    def trial(self, t: int) -> dict:
        T = self.exp.trials
        P.log(f"trial {t + 1}/{T}: checking server")
        restarted = self._ensure_server()
        trig = self.exp.fault.trigger
        P.log(f"trial {t + 1}/{T}: sending {len(self.items)} requests, fault "
              f"{self.exp.fault.kind}" + (f" on request {trig.request_index} after "
                                          f"{trig.after_output_tokens} tokens" if trig else ""))
        row: dict = {"trial": t, "instance": self.instance, "restarted_before": restarted}
        if restarted and self.instance > 0:
            row["cross_instance"] = self.cross_instance_check()
        srv = self.srv
        m0 = S.metrics(srv)
        n_events_before = len(S.read_events(srv.events_path))
        ext = None
        ext_log: list = []
        if self.exp.fault.kind in EXTERNAL_KINDS:
            ext = ExternalInjector(self.exp.fault.kind, self.exp.fault.params, srv, ext_log)
        t0 = time.monotonic()
        recs, info = asyncio.run(self._pass("t", t, self.items, ext))
        row["pass_s"] = time.monotonic() - t0
        row["barrier"] = info["barrier"]
        if ext is not None:
            ext.cleanup()
            row["external"] = ext_log
            for rec in ext_log:
                if "mono" in rec:
                    rec["engine_tokens_at_fire"] = engine_observed_tokens_at(
                        srv.events_path, t, rec["mono"])
        # Server fate: does the front end stay up, exit, or go unhealthy?
        t_exit = None
        w0 = time.monotonic()
        while time.monotonic() - w0 < EXIT_WATCH_S:
            if not srv.alive():
                t_exit = time.monotonic() - w0
                break
            time.sleep(0.5)
        row.update(api_alive=srv.alive(), api_exit_after_s=t_exit,
                   api_returncode=srv.proc.returncode, health=S.health(srv))
        new_events = S.read_events(srv.events_path)[n_events_before:]
        row["engine_events"] = [e for e in new_events if e["event"] != "observe"]
        if srv.alive():
            m1 = S.metrics(srv)
            row["metric_deltas"] = {k: m1[k] - m0.get(k, 0.0) for k in m1
                                    if k.endswith("_total") and m1[k] != m0.get(k, 0.0)}
        if self.exp.ft_retry_after_s is not None and srv.alive():
            row["ft_recovery"] = self._ft_retry()
        parsed = self._record("t", t, recs, info)
        labels = []
        for rec, p in zip(recs, parsed):
            it = self.items[rec.index]
            res = C.classify(p, self.refs[rec.index], it.gold, sdk_view(rec))
            res.update(phase="t", run=t, instance=self.instance, index=rec.index,
                       is_target=(self.exp.fault.trigger is not None
                                  and rec.index == self.exp.fault.trigger.request_index))
            labels.append((rec.index, res["label"], res["n_tokens"]))
            self._emit("requests", res)
        row["labels"] = labels
        fires = [e for e in row["engine_events"] if e["event"] == "fire"]
        if fires:
            f = fires[0]
            P.log(f"trial {t + 1}/{T}: fault fired in engine at step {f['step']} "
                  f"(target had {f['n_out']} tokens)")
        for e in row.get("external") or []:
            P.log(f"trial {t + 1}/{T}: external fault fired when client saw "
                  f"{e.get('client_tokens_seen')} tokens (engine had "
                  f"{e.get('engine_tokens_at_fire')})" +
                  (f"; injector error: {e['error']}" if e.get("error") else ""))
        if self.exp.fault.kind not in ("none",) and not fires and not row.get("external"):
            P.log(f"trial {t + 1}/{T}: WARNING fault did not fire")
        counts = Counter(l for _, l, _ in labels)
        P.log(f"trial {t + 1}/{T}: done in {P.fmt_s(row['pass_s'])} | "
              + ", ".join(f"{k} {v}" for k, v in counts.most_common())
              + f" | API server {'alive' if row['api_alive'] else 'EXITED'}, health {row['health']}")
        if self.exp.post_fault_probe:
            row["probe"] = self._probe(t)
            P.log(f"trial {t + 1}/{T}: next request after fault -> {row['probe']['label']}")
        self._emit("trials", row)
        return row

    def _ft_retry(self) -> dict:
        time.sleep(self.exp.ft_retry_after_s)
        base = self.srv.base
        out = {"status_before": _get_json(base + "/fault_tolerance/status")}
        try:
            r = httpx.post(base + "/fault_tolerance/apply", json={"instruction": "retry"},
                           timeout=30.0)
            out["apply"] = [r.status_code, r.text[:300]]
        except httpx.HTTPError as e:
            out["apply"] = type(e).__name__
        time.sleep(5.0)
        out["status_after"] = _get_json(base + "/fault_tolerance/status")
        return out

    def _probe(self, t: int) -> dict:
        """One fresh request after the trial: is the service usable again?"""
        it = self.items[0]
        if self.srv is None or not self.srv.alive():
            return {"label": "SERVER_DOWN"}
        recs, _ = asyncio.run(self._pass("p", t, [it]))
        p = parse(recs[0])
        res = C.classify(p, self.refs[it.index], it.gold)
        self._emit("recordings", {"phase": "p", "run": t, "instance": self.instance,
                                  **recs[0].to_json()})
        return {"label": res["label"], "status": p.status, "transport_error": p.transport_error}

    # ------------------------------------------------------------------ driver
    def run(self) -> dict:
        self._start()
        try:
            self.baseline()
            trials = [self.trial(t) for t in range(self.exp.trials)]
        finally:
            if self.srv is not None:
                S.stop(self.srv)
            for fh in self._fh.values():
                fh.close()
        summary = summarize(self.exp, self.refs, trials)
        (self.dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
        P.log(f"experiment done: labels {summary['label_counts']} | reproducible "
              f"{summary['reproducible_labels']} (GRIEF quorum "
              f"{'met' if summary['grief_quorum_met'] else 'NOT met'}) | results {self.dir}")
        return summary


def _get_json(url: str):
    try:
        r = httpx.get(url, timeout=10.0)
        return r.json() if r.headers.get("content-type", "").startswith("application/json") \
            else [r.status_code, r.text[:300]]
    except (httpx.HTTPError, ValueError) as e:
        return type(e).__name__


def summarize(exp: Experiment, refs: dict, trials: list[dict]) -> dict:
    T = len(trials)
    sigs = [tuple(sorted(tr["labels"])) for tr in trials]
    label_sigs = [tuple(sorted((i, l) for i, l, _ in tr["labels"])) for tr in trials]
    modal_full = Counter(sigs).most_common(1)[0][1]
    modal_lab = Counter(label_sigs).most_common(1)[0][1]
    quorum = math.ceil(2 * T / 3)  # GRIEF's confirmation rule: >= ceil(2k/3) of k reruns
    counts = Counter(l for tr in trials for _, l, _ in tr["labels"])
    return {
        "id": exp.id, "title": exp.title, "kind": exp.fault.kind,
        "trigger_side": ("engine" if exp.fault.kind in ENGINE_KINDS else
                         "client" if exp.fault.kind in EXTERNAL_KINDS else "none"),
        "baseline_deterministic": sum(r.deterministic for r in refs.values()),
        "baseline_of": len(refs),
        "trials": T,
        "label_counts": dict(counts),
        "reproducible_labels": f"{modal_lab}/{T}",
        "reproducible_labels_and_token_counts": f"{modal_full}/{T}",
        "grief_quorum_met": modal_lab >= quorum,
        "modal_signature": [list(x) for x in Counter(label_sigs).most_common(1)[0][0]],
        "api_exited": sum(1 for tr in trials if not tr["api_alive"]),
        "probe_labels": dict(Counter(tr.get("probe", {}).get("label") for tr in trials)),
        "cross_instance": [tr["cross_instance"] for tr in trials if "cross_instance" in tr],
    }
