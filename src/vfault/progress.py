"""Human-readable progress lines, so a long Slurm job can be followed with `tail -f`.

Every line is timestamped, flushed immediately, and written to two places:
  * stdout  -> the Slurm output file (vfault-catalogue-<jobid>.out)
  * <out>/progress.log -> one file for the whole batch, readable while the job runs
Format:  2026-11-27 14:03:12 [ 3/21 F02_engine_sigkill_nonstream] trial 2/5 ... message
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

_file: Path | None = None
_ctx = ""
_t_batch = time.monotonic()


def set_file(path: str | Path) -> None:
    global _file
    _file = Path(path)
    _file.parent.mkdir(parents=True, exist_ok=True)


def set_context(ctx: str) -> None:
    global _ctx
    _ctx = ctx


def fmt_s(seconds: float) -> str:
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}h{m:02d}m{s:02d}s" if h else f"{m}m{s:02d}s" if m else f"{s}s"


def log(msg: str) -> None:
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} [{_ctx}] {msg}" if _ctx else \
        f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    if _file is not None:
        with open(_file, "a") as fh:
            fh.write(line + "\n")


def elapsed_batch() -> str:
    return fmt_s(time.monotonic() - _t_batch)
