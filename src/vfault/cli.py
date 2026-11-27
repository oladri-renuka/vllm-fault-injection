"""vfault CLI.

  vfault run configs/faults/F01_engine_sigkill.json --model $MODEL --data data/gsm8k --out results
  vfault report results            # writes results/CATALOGUE.md
  vfault check configs/faults/*.json   # validate specs without a GPU
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from vfault.spec import load_experiment


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="vfault")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run one or more experiment specs")
    r.add_argument("specs", nargs="+")
    r.add_argument("--model", required=True, help="local path of the HF model snapshot")
    r.add_argument("--data", required=True, help="directory with GSM8K train.jsonl/test.jsonl")
    r.add_argument("--out", default="results")
    r.add_argument("--port", type=int, default=8000)
    r.add_argument("--allow-version-mismatch", action="store_true")
    r.add_argument("--skip-done", action="store_true", help="skip specs with a summary.json")
    rep = sub.add_parser("report", help="build the failure catalogue")
    rep.add_argument("results", nargs="?", default="results")
    chk = sub.add_parser("check", help="validate spec files")
    chk.add_argument("specs", nargs="+")
    a = ap.parse_args(argv)

    if a.cmd == "check":
        for s in a.specs:
            e = load_experiment(s)
            print(f"ok  {e.id:32s} {e.fault.kind:22s} digest={e.digest()}")
        return 0
    if a.cmd == "report":
        from vfault.report import build

        text = build(a.results)
        Path(a.results, "CATALOGUE.md").write_text(text)
        print(f"wrote {Path(a.results, 'CATALOGUE.md')}")
        return 0

    import time

    from vfault import progress as P
    from vfault.runner import Runner

    P.set_file(Path(a.out, "progress.log"))
    exps = [load_experiment(s) for s in a.specs]  # fail on a bad spec before any GPU work
    N = len(exps)
    P.log(f"batch start: {N} experiments -> {a.out} (follow with: tail -f {Path(a.out, 'progress.log')})")
    failed, done, durations = [], [], []
    for i, exp in enumerate(exps, 1):
        P.set_context(f"{i:>2}/{N} {exp.id}")
        if a.skip_done and Path(a.out, exp.id, "summary.json").exists():
            P.log("skip (summary.json exists)")
            continue
        P.log(f"START {exp.title} | fault {exp.fault.kind} | {exp.trials} trials, "
              f"{exp.baseline_runs} baselines")
        t0 = time.monotonic()
        try:
            Runner(exp, a.model, a.data, a.out, a.port, a.allow_version_mismatch).run()
            done.append(exp.id)
        except Exception as e:  # one broken experiment must not abort the batch
            failed.append(exp.id)
            Path(a.out, exp.id).mkdir(parents=True, exist_ok=True)
            Path(a.out, exp.id, "ERROR.txt").write_text(f"{type(e).__name__}: {e}\n")
            P.log(f"FAILED {type(e).__name__}: {e}")
        durations.append(time.monotonic() - t0)
        left = N - i
        eta = P.fmt_s(sum(durations) / len(durations) * left) if left else "0s"
        P.set_context("")
        P.log(f"progress: {i}/{N} experiments ({len(done)} ok, {len(failed)} failed) | "
              f"this one took {P.fmt_s(durations[-1])} | elapsed {P.elapsed_batch()} | "
              f"~{eta} left")
    P.set_context("")
    P.log(f"batch finished in {P.elapsed_batch()}: {len(done)} ok, {len(failed)} failed"
          + (f" ({', '.join(failed)})" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
