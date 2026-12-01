"""Start, watch and stop one `vllm serve` instance with the vfault plugin armed."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

import httpx

from vfault import progress as P


@dataclass
class ServerInstance:
    proc: subprocess.Popen
    port: int
    log_path: Path
    events_path: Path
    instance: int

    @property
    def base(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    @property
    def api_pid(self) -> int:
        return self.proc.pid

    def engine_pid(self) -> int | None:
        """PID that built the Scheduler, as logged by the plugin (see plugin.py)."""
        for ev in read_events(self.events_path):
            if ev["event"] == "scheduler_init":
                return ev["pid"]
        return None

    def alive(self) -> bool:
        return self.proc.poll() is None


def read_events(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text().splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            pass  # a line cut by SIGKILL mid-write (fsync makes this rare, not impossible)
    return out


def start(model: str, port: int, args: tuple[str, ...], env_extra: dict[str, str],
          plugin_spec: dict, run_dir: Path, instance: int,
          ready_timeout_s: float | None = None) -> ServerInstance:
    if ready_timeout_s is None:
        # Startup time depends on the filesystem the runtime is read from (16.5 min just to
        # import vLLM from the cluster's Lustre scratch, smoke job 24361179), so it is set per site.
        ready_timeout_s = float(os.environ.get("VFAULT_READY_TIMEOUT_S", "1200"))
    run_dir.mkdir(parents=True, exist_ok=True)
    spec_path = run_dir / f"plugin_spec.i{instance}.json"
    spec_path.write_text(json.dumps(plugin_spec, indent=2))
    events = run_dir / f"engine_events.i{instance}.jsonl"
    log = run_dir / f"server.i{instance}.log"
    env = dict(os.environ)
    env.update({
        "VLLM_PLUGINS": "vfault",          # load only our general plugin
        "VFAULT_SPEC": str(spec_path),
        "VFAULT_EVENTS": str(events),
        "VLLM_SERVER_DEV_MODE": "1",       # /pause, /resume, /reset_prefix_cache routes
        **env_extra,
    })
    cmd = ["vllm", "serve", model, "--host", "127.0.0.1", "--port", str(port),
           "--served-model-name", "model", "--seed", "0", *args]
    fh = open(log, "w")
    fh.write("# " + " ".join(cmd) + "\n")
    fh.flush()
    proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env,
                            start_new_session=True)  # own process group: kill all children
    srv = ServerInstance(proc, port, log, events, instance)
    P.log(f"server instance {instance}: starting vllm serve (pid {proc.pid}, port {port}); "
          f"log {log}")
    t0 = time.monotonic()
    deadline = t0 + ready_timeout_s
    next_beat = t0 + 30.0
    while time.monotonic() < deadline:
        if not srv.alive():
            P.log(f"server instance {instance}: EXITED during startup rc={proc.returncode}; "
                  f"last log line: {_last_line(log)}")
            raise RuntimeError(f"vllm serve exited during startup (rc={proc.returncode}); "
                               f"see {log}")
        try:
            if httpx.get(srv.base + "/health", timeout=2.0).status_code == 200:
                P.log(f"server instance {instance}: ready after "
                      f"{P.fmt_s(time.monotonic() - t0)}")
                return srv
        except httpx.HTTPError:
            pass
        if time.monotonic() >= next_beat:
            # Model load + torch.compile + CUDA-graph capture takes minutes; show it is moving.
            P.log(f"server instance {instance}: still starting "
                  f"({P.fmt_s(time.monotonic() - t0)}) | vllm: {_last_line(log)}")
            next_beat += 30.0
        time.sleep(2.0)
    stop(srv)
    P.log(f"server instance {instance}: NOT READY after {P.fmt_s(ready_timeout_s)}")
    raise TimeoutError(f"server not ready after {ready_timeout_s}s; see {log}")


def _last_line(path: Path, width: int = 140) -> str:
    try:
        with open(path, "rb") as fh:
            fh.seek(0, 2)
            fh.seek(max(0, fh.tell() - 4096))
            lines = [l for l in fh.read().decode(errors="replace").splitlines() if l.strip()]
        return lines[-1][:width] if lines else "(empty)"
    except OSError:
        return "(no log)"


def health(srv: ServerInstance) -> int | str:
    try:
        return httpx.get(srv.base + "/health", timeout=3.0).status_code
    except httpx.HTTPError as e:
        return type(e).__name__


def metrics(srv: ServerInstance) -> dict[str, float]:
    """Unlabeled-sum of every vllm:* sample. Enough for before/after deltas."""
    try:
        text = httpx.get(srv.base + "/metrics", timeout=5.0).text
    except httpx.HTTPError:
        return {}
    out: dict[str, float] = {}
    for line in text.splitlines():
        if not line.startswith("vllm:"):
            continue
        name_labels, _, value = line.rpartition(" ")
        name = name_labels.split("{", 1)[0]
        try:
            out[name] = out.get(name, 0.0) + float(value)
        except ValueError:
            pass
    return out


def stop(srv: ServerInstance, grace_s: float = 30.0) -> None:
    P.log(f"server instance {srv.instance}: stopping")
    if srv.alive():
        try:
            os.killpg(srv.proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            srv.proc.wait(grace_s)
        except subprocess.TimeoutExpired:
            pass
    # The engine core may outlive a crashed API server; sweep the whole group.
    try:
        os.killpg(srv.proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    try:
        srv.proc.wait(10)
    except subprocess.TimeoutExpired:
        pass
