"""Faults fired from outside the server when the CLIENT has seen K tokens of the target.

These are the triggers a black-box chaos tool can use. They are kept for two reasons:
some failures (API-server death, a co-tenant on the GPU, OS-level SIGSTOP) can only be
produced from outside, and comparing them with the engine-side triggers measures how
much reproducibility a client-observed trigger costs (the server is usually a few
tokens ahead of what the client has read when the signal lands).
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import httpx

from vfault.server import ServerInstance

# A co-tenant that grabs GPU memory. Runs as a separate process on the same device,
# which is the realistic case (a second job / sidecar), not an in-process balloon.
_HOG = r"""
import sys, time, torch
gib = float(sys.argv[1]); hold = float(sys.argv[2])
bufs, want = [], int(gib * (1 << 30)); chunk = 256 << 20; got = 0
while got < want and chunk >= (2 << 20):
    try:
        bufs.append(torch.empty(min(chunk, want - got), dtype=torch.uint8, device="cuda")); got += bufs[-1].numel()
    except torch.OutOfMemoryError:
        chunk //= 2
print(f"HOG_READY {got}", flush=True)
time.sleep(hold)
"""


class ExternalInjector:
    def __init__(self, kind: str, params: dict, srv: ServerInstance, log: list):
        self.kind, self.params, self.srv, self.log = kind, params, srv, log
        self.fired = threading.Event()
        self.hog: subprocess.Popen | None = None

    def maybe_fire(self, tokens_seen: int, k: int) -> None:
        if self.fired.is_set() or tokens_seen < k:
            return
        self.fired.set()
        rec = {"t": time.time(), "mono": time.monotonic(), "kind": self.kind,
               "client_tokens_seen": tokens_seen}
        # Fire on a thread: the client's event loop must keep reading the stream.
        threading.Thread(target=self._fire, args=(rec,), daemon=True).start()

    def _fire(self, rec: dict) -> None:
        try:
            getattr(self, "_do_" + self.kind)(rec)
        except Exception as e:  # noqa: BLE001
            rec["error"] = f"{type(e).__name__}: {e}"
        self.log.append(rec)

    def _do_ext_sigkill_engine(self, rec):
        pid = self.srv.engine_pid()
        rec["pid"] = pid
        os.kill(pid, signal.SIGKILL)

    def _do_ext_sigkill_api(self, rec):
        rec["pid"] = self.srv.api_pid
        os.kill(self.srv.api_pid, signal.SIGKILL)

    def _do_ext_sigstop_engine(self, rec):
        pid = self.srv.engine_pid()
        seconds = float(self.params.get("seconds", 10.0))
        rec.update(pid=pid, seconds=seconds)
        os.kill(pid, signal.SIGSTOP)
        time.sleep(seconds)
        os.kill(pid, signal.SIGCONT)
        rec["resumed_mono"] = time.monotonic()

    def _do_ext_reset_prefix_cache(self, rec):
        r = httpx.post(self.srv.base + "/reset_prefix_cache",
                       params={"reset_running_requests": "true"}, timeout=30.0)
        rec.update(http_status=r.status_code, body=r.text[:200])

    def _do_ext_gpu_hog(self, rec):
        gib, hold = float(self.params.get("gib", 8)), float(self.params.get("hold_s", 30))
        self.hog = subprocess.Popen([sys.executable, "-c", _HOG, str(gib), str(hold)],
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        # torch may print allocator warnings before HOG_READY (catalogue job 24370178 recorded
        # only such a warning), so read until the report line, keeping the rest as context.
        other: list[str] = []
        got = None
        for line in self.hog.stdout:
            line = line.strip()
            if line.startswith("HOG_READY"):
                got = int(line.split()[1])
                break
            other.append(line[:200])
        rec.update(gib=gib, hold_s=hold, hog_pid=self.hog.pid, hog_bytes=got,
                   hog_gib=None if got is None else round(got / (1 << 30), 2),
                   hog_other_output=other[-5:])

    def cleanup(self) -> None:
        if self.hog is not None and self.hog.poll() is None:
            self.hog.kill()
            self.hog.wait(10)


def engine_observed_tokens_at(events_path: Path, run: int, mono: float) -> int | None:
    """Server-side token count of the target at a client-side instant (needs observe=true).

    Both timestamps come from time.monotonic() on the same node, so they are
    directly comparable (CLOCK_MONOTONIC is system-wide on Linux).
    """
    from vfault.server import read_events

    best = None
    for ev in read_events(events_path):
        if ev["event"] == "observe" and ev["run"] == run and ev["mono"] <= mono:
            best = ev["n_out"]
    return best
