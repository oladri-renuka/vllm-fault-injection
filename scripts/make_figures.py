"""Draw the README / FINDINGS figures from results/*/summary.json (nothing else is read).

    python scripts/make_figures.py            # writes docs/figures/*_{light,dark}.png

Figure 1 (outcomes): for every experiment, the labels of its 40 trial requests (8 per trial x 5
trials) as one stacked bar, with whether the API server exited. Figure 2 (reproducibility):
in how many of the 5 trials each experiment reproduced its modal outcome, by label alone and
by label plus token count.

Colours: the dataviz skill's reference categorical palette, slots 1-5 in their fixed order
(validated with its validate_palette.js: all hard checks pass in both modes; light mode warns
on contrast, so every segment wide enough carries its count). OK is a neutral grey on
purpose: it is the "nothing happened" outcome and should recede. Light and dark versions are
separate selections, not an inversion.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = ROOT / "docs" / "figures"

THEMES = {
    "light": dict(surface="#fcfcfb", ink="#0b0b0b", ink2="#52514e", muted="#898781",
                  grid="#e1e0d9", axis="#c3c2b7", ok="#d4d3cc",
                  series=["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"],
                  on_fill={"#eda100": "#0b0b0b"}),
    "dark": dict(surface="#1a1a19", ink="#f0efec", ink2="#c3c2b7", muted="#898781",
                 grid="#2c2c2a", axis="#383835", ok="#4a4945",
                 series=["#3987e5", "#d95926", "#199e70", "#c98500", "#d55181"],
                 on_fill={}),
}
# Stack order = severity of what the client gets back; each label keeps one slot in every
# bar and both figures (colour follows the label, never its position in a bar).
LABELS = ["OK", "LATENCY_CLIFF", "NUMERIC_DIVERGENCE", "CORRUPTED", "CLEAN_ERROR", "DROPPED"]
NICE = {"OK": "OK (identical tokens)", "LATENCY_CLIFF": "Latency cliff (identical tokens)",
        "NUMERIC_DIVERGENCE": "Numeric divergence (exact tie)",
        "CORRUPTED": "Corrupted (gap 0.125 = 1 bf16 step)",
        "CLEAN_ERROR": "Clean error (SDK raises)", "DROPPED": "Dropped (connection cut)"}

# Rows top to bottom, grouped the way FINDINGS.md discusses them.
ROWS = [
    ("F00_control", "F00 no fault (control)"),
    (None, "Crashes"),
    ("F01_engine_sigkill_stream", "F01 engine SIGKILL, stream"),
    ("F02_engine_sigkill_nonstream", "F02 engine SIGKILL, non-stream"),
    ("F03_engine_sigkill_keepalive", "F03 engine SIGKILL, keep-alive"),
    ("F04_engine_exception_stream", "F04 exception in engine step"),
    ("F17_ext_sigkill_engine", "F17 external SIGKILL, engine"),
    ("F18_ext_sigkill_api", "F18 external SIGKILL, API server"),
    (None, "Memory"),
    ("F06_cuda_oom_balloon", "F06 CUDA OOM, cache released"),
    ("F07_cuda_oom_balloon_cached", "F07 CUDA OOM, in-process*"),
    ("F19_oom_long_context", "F19 CUDA OOM during prefill"),
    ("F08_ext_gpu_hog", "F08 co-tenant takes 5.84 GiB"),
    (None, "One bad request"),
    ("F15_request_error_stream", "F15 per-request error, stream"),
    ("F16_request_error_nonstream", "F16 per-request error, non-stream"),
    (None, "Time only"),
    ("F09_engine_stall_10s", "F09 engine stall 10 s"),
    ("F10_ext_sigstop_engine_30s", "F10 SIGSTOP engine 30 s"),
    (None, "Preemption (KV dropped)"),
    ("F11_preempt_all", "F11 preempt all, async"),
    ("F12_preempt_all_sync", "F12 preempt all, sync"),
    ("F14_ext_reset_prefix_cache", "F14 preempt all via HTTP"),
    ("F13_preempt_all_no_invariance", "F13 preempt all, no batch invariance"),
    ("N01_natural_kv_pressure", "N01 small KV cache (no preemption)"),
    (None, "Refused by vLLM"),
    ("F05_engine_exception_ft", "F05 fault-tolerance mode, 1 GPU"),
]


def load() -> dict[str, dict]:
    out = {}
    for exp_id, _ in ROWS:
        if exp_id is None:
            continue
        p = RESULTS / exp_id / "summary.json"
        out[exp_id] = json.loads(p.read_text()) if p.exists() else None
    return out


def style(ax, t):
    ax.set_facecolor(t["surface"])
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(t["axis"])
    ax.tick_params(colors=t["muted"], length=0, labelsize=9)
    ax.xaxis.grid(True, color=t["grid"], linewidth=0.6)
    ax.set_axisbelow(True)


def fig_outcomes(data, mode):
    t = THEMES[mode]
    colour = {"OK": t["ok"], **{l: t["series"][i] for i, l in enumerate(LABELS[1:])}}
    fig, ax = plt.subplots(figsize=(10, 9.2), dpi=160)
    fig.patch.set_facecolor(t["surface"])
    style(ax, t)
    n = len(ROWS)
    for i, (exp_id, name) in enumerate(ROWS):
        y = n - 1 - i
        if exp_id is None:   # group header
            ax.text(-0.5, y, name.upper(), ha="right", va="center", fontsize=8.5,
                    color=t["ink2"], fontweight="bold")
            continue
        ax.text(-0.5, y, name, ha="right", va="center", fontsize=9, color=t["ink"])
        s = data[exp_id]
        if s is None:
            ax.text(0.5, y, "server refused to start (needs data parallelism > 1)",
                    va="center", fontsize=8.5, color=t["ink2"], style="italic")
            continue
        x = 0.0
        for lab in LABELS:
            k = s["label_counts"].get(lab, 0)
            if not k:
                continue
            # 2px surface gap between fills: draw the bar slightly short of its share.
            ax.barh(y, k - 0.25, left=x + 0.125, height=0.62, color=colour[lab], linewidth=0)
            if k >= 3:
                ink = "#ffffff" if lab != "OK" else t["ink2"]
                ink = t["on_fill"].get(colour[lab], ink)
                ax.text(x + k / 2, y, str(k), ha="center", va="center", fontsize=8, color=ink)
            x += k
        # Server fate from the trials, and from the fresh request sent after each one.
        probe_ok = set(s.get("probe_labels", {})) <= {"OK", "LATENCY_CLIFF"}
        if s["api_exited"]:
            fate, strong = f"server exits {s['api_exited']}/5", True
        elif not probe_ok:
            fate, strong = "up, later requests fail", True
        else:
            fate, strong = "server stays up", False
        ax.text(40.8, y, fate, va="center", fontsize=8.5, color=t["ink"] if strong else t["muted"])
    ax.set_xlim(0, 40)
    ax.set_ylim(-0.7, n - 0.3)
    ax.set_yticks([])
    ax.set_xticks([0, 8, 16, 24, 32, 40])
    ax.set_xlabel("trial requests (8 per trial x 5 trials)", color=t["ink2"], fontsize=9)
    handles = [plt.Rectangle((0, 0), 1, 1, color=colour[l]) for l in LABELS]
    leg = fig.legend(handles, [NICE[l] for l in LABELS], loc="upper center", ncol=3,
                     frameon=False, fontsize=8.5, bbox_to_anchor=(0.56, 0.955),
                     handlelength=1.0, handleheight=1.0, columnspacing=1.4)
    for txt in leg.get_texts():
        txt.set_color(t["ink2"])
    fig.suptitle("What the client got back, per injected fault (vLLM 0.33.0, Llama-3.1-8B, H100)",
                 x=0.56, y=0.995, fontsize=11.5, color=t["ink"], fontweight="bold")
    fig.text(0.02, 0.012, "* The in-process balloon shares vLLM's allocator, so F07 repeats F06 by "
             "construction (FINDINGS.md section 5).\nDamaged responses the openai SDK accepted as "
             "success: 10 of 800, all in F13, all at tokens tied at bf16 precision.",
             fontsize=7.5, color=t["muted"], linespacing=1.5)
    fig.subplots_adjust(left=0.36, right=0.86, top=0.885, bottom=0.085)
    return fig


def fig_repro(data, mode):
    t = THEMES[mode]
    rows = [(e, nm) for e, nm in ROWS if e is not None and data.get(e)]
    fig, ax = plt.subplots(figsize=(8.6, 6.6), dpi=160)
    fig.patch.set_facecolor(t["surface"])
    style(ax, t)
    n = len(rows)
    a, b = t["series"][0], t["series"][1]
    for i, (e, nm) in enumerate(rows):
        y = n - 1 - i
        s = data[e]
        lab = int(s["reproducible_labels"].split("/")[0])
        tok = int(s["reproducible_labels_and_token_counts"].split("/")[0])
        ax.plot([tok, lab], [y, y], color=t["axis"], linewidth=2, zorder=1)
        ax.scatter([lab], [y], s=64, color=a, zorder=3, edgecolors=t["surface"], linewidths=2)
        ax.scatter([tok], [y], s=64, color=b, zorder=2, marker="D",
                   edgecolors=t["surface"], linewidths=2)
        ax.text(-0.25, y, nm, ha="right", va="center", fontsize=8.5, color=t["ink"])
        if lab < 5 or tok < 5:
            why = {"F08_ext_gpu_hog": "trial 5 slower; tokens identical",
                   "F12_preempt_all_sync": "recompute pause straddles 1 s",
                   "F13_preempt_all_no_invariance": "recompute pause straddles 1 s",
                   "F17_ext_sigkill_engine": "client-side kill races engine",
                   "F18_ext_sigkill_api": "client-side kill races engine"}.get(e, "")
            ax.text(5.55, y, why, va="center", fontsize=8, color=t["ink2"])
    ax.set_xlim(-0.1, 5.35)   # room so markers at 5 are not clipped
    ax.set_ylim(-0.7, n - 0.3)
    ax.set_yticks([])
    ax.set_xticks(range(6))
    ax.set_xlabel("trials (of 5) matching the modal outcome", color=t["ink2"], fontsize=9)
    h = [plt.Line2D([], [], marker="o", linestyle="", color=a, markersize=8),
         plt.Line2D([], [], marker="D", linestyle="", color=b, markersize=7)]
    leg = fig.legend(h, ["same label for every request", "same label and token count (under the dot where equal)"],
                     loc="upper center", ncol=2, frameon=False, fontsize=8.5,
                     bbox_to_anchor=(0.52, 0.945))
    for txt in leg.get_texts():
        txt.set_color(t["ink2"])
    fig.suptitle("Outcomes replay from seed and spec", x=0.52, y=0.99, fontsize=11.5,
                 color=t["ink"], fontweight="bold")
    fig.subplots_adjust(left=0.4, right=0.68, top=0.87, bottom=0.08)
    return fig


def main() -> int:
    data = load()
    missing = [e for e, s in data.items() if s is None]
    print(f"[figures 1/3] loaded {len(data) - len(missing)} summaries from {RESULTS} "
          f"(no summary: {', '.join(missing) or 'none'})")
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [("outcomes", fig_outcomes), ("reproducibility", fig_repro)]
    done = 0
    for name, fn in jobs:
        for mode in THEMES:
            fig = fn(data, mode)
            path = OUT / f"{name}_{mode}.png"
            fig.savefig(path, facecolor=fig.get_facecolor())
            plt.close(fig)
            done += 1
            print(f"[figures 2/3] {done}/{len(jobs) * len(THEMES)} wrote {path.relative_to(ROOT)}")
    print("[figures 3/3] done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
