"""Print the evidence behind catalogue entries that need a closer look.

Standard library only, so it runs with the login node's python3 (no vLLM import):
    python3 scripts/inspect_results.py $VF_ROOT/results F07_cuda_oom_balloon_cached F13_...

Per experiment it prints, per trial: the label of every request, engine events other than
the per-step observations (fire, balloon_inflated, preempt_all_done, ...), what an
external injector reported, and, for every request that is not OK, the evidence the
classifier used (where the tokens diverge, the near-tie advantage, latency vs baseline).
It ends with the last traceback frames from the server logs, to show where a crash came from.
"""

from __future__ import annotations

import json
import re
import statistics
import sys
from pathlib import Path


def rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text().splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return out


def short(v, n=160) -> str:
    s = json.dumps(v, default=str)
    return s if len(s) <= n else s[:n] + "..."


def inspect(d: Path) -> None:
    print(f"\n===== {d.name}")
    reqs = rows(d / "requests.jsonl")
    base = {}
    for r in reqs:
        if r.get("phase") == "b":
            base.setdefault(r["index"], []).append(r)
    for t in rows(d / "trials.jsonl"):
        n = t["trial"]
        print(f"-- trial {n + 1}: instance {t.get('instance')}, restarted {t.get('restarted_before')}, "
              f"pass {t.get('pass_s', 0):.1f}s, api_alive {t.get('api_alive')}")
        print(f"   labels (index, label, n_tokens): {t.get('labels')}")
        for e in t.get("engine_events") or []:
            print(f"   engine event: {short({k: v for k, v in e.items() if k not in ('pid',)}, 220)}")
        for e in t.get("external") or []:
            print(f"   external: {short(e, 220)}")
        for r in reqs:
            if r.get("phase") != "t" or r.get("run") != n or r.get("label") == "OK":
                continue
            b = base.get(r["index"], [])
            be2e = [x["e2e"] for x in b if x.get("e2e") is not None]
            bgap = [x["max_gap"] for x in b if x.get("max_gap") is not None]
            print(f"   req {r['index']}{' (target)' if r.get('is_target') else ''}: {r['label']} "
                  f"n_tok {r.get('n_tokens')}/{r.get('n_ref_tokens')} diverge_at {r.get('diverge_at')} "
                  f"adv {r.get('near_tie_adv')} finish {r.get('finish_reason')} "
                  f"answer_correct {r.get('answer_correct')} sdk_raised {r.get('sdk_raised')} | "
                  f"e2e {r.get('e2e') or 0:.2f}s (base med {statistics.median(be2e) if be2e else 0:.2f}, "
                  f"max {max(be2e) if be2e else 0:.2f}) gap {r.get('max_gap') or 0:.2f}s "
                  f"(base max {max(bgap) if bgap else 0:.2f}) err {short(r.get('error_events'), 120)}")
    for log in sorted(d.glob("server.i*.log")):
        text = log.read_text(errors="replace").splitlines()
        hits = [i for i, l in enumerate(text) if re.search(r"OutOfMemoryError|Traceback|EngineDeadError", l)]
        if not hits:
            continue
        i = hits[0]
        frames = [l for l in text[i:i + 400] if re.search(r'File "|Error|error', l)]
        print(f"-- {log.name}: first error at line {i + 1}; frames and errors:")
        for l in frames[:40]:
            print("   " + l.strip()[:220])
        break  # one log is enough; the trials repeat


if __name__ == "__main__":
    root = Path(sys.argv[1])
    for name in sys.argv[2:]:
        inspect(root / name)
