"""Classify one request's client-visible outcome against the fault-free baseline.

Labels (first match wins, in this order):
  CLEAN_ERROR        HTTP >= 400 with an error body, or an {"error": ...} event in the stream.
                     The caller is told something went wrong.
  HANG               no progress until the client deadline (read timeout / trial deadline).
  DROPPED            the transfer broke: no response, a transport error mid-body, a stream
                     that ended without [DONE], or a non-stream body that is not valid JSON.
  EMPTY              HTTP 200, a well-formed response, zero generated tokens.
  TRUNCATED_SILENT   HTTP 200, well-formed, tokens are a strict prefix of the baseline, and
                     finish_reason is one an application treats as normal ("stop", "length")
                     or absent. Indistinguishable from a short answer.
  TRUNCATED_FLAGGED  as above, but finish_reason is something else (e.g. vLLM's "abort").
                     Detectable only by a caller who checks for a non-OpenAI value.
  CORRUPTED          well-formed, but the token sequence departs from the baseline at a
                     position that fails GRIEF's near-tie test (or runs past the baseline's end).
  NUMERIC_DIVERGENCE departs from the baseline only at a near-tie (benign numerics, not a fault).
  LATENCY_CLIFF      tokens identical to the baseline, but end-to-end time or the largest
                     inter-chunk gap is far outside the baseline's range.
  OK                 tokens identical, latency in range.

Near-tie test (GRIEF, arXiv 2605.11202, Algorithm 1): at the first differing position p,
the divergence is benign iff the baseline token is in the trial's top-N at p and the
trial token's logprob advantage over it is < epsilon. GRIEF does not publish N or
epsilon; we use N = 5 (the top_logprobs we request) and epsilon = 0.1 nats, and every
row records p and the advantage so the threshold can be re-applied offline.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass

from vfault.client import Parsed
from vfault.workload import extract_answer

NEAR_TIE_EPS = 0.1
NORMAL_FINISH = {"stop", "length", None}
CLIFF_E2E_RATIO, CLIFF_E2E_ABS_S = 2.0, 1.0
CLIFF_GAP_RATIO, CLIFF_GAP_ABS_S = 5.0, 1.0


@dataclass
class Reference:
    """The fault-free answer for one workload index, from >= 2 baseline runs."""
    tokens: list[str]
    deterministic: bool          # all baseline runs produced identical tokens
    finish_reason: str | None
    e2e: list[float]
    max_gap: list[float]
    correct: bool | None         # baseline's GSM8K answer matched gold


def build_reference(runs: list[Parsed], gold: str) -> Reference:
    seqs = [tuple(p.tokens) for p in runs]
    modal = max(set(seqs), key=seqs.count)
    rep = runs[seqs.index(modal)]
    return Reference(tokens=list(modal), deterministic=len(set(seqs)) == 1,
                     finish_reason=rep.finish_reason,
                     e2e=[p.e2e for p in runs if p.e2e is not None],
                     max_gap=[p.max_gap for p in runs if p.max_gap is not None],
                     correct=extract_answer(rep.text) == gold)


def first_divergence(a: list[str], b: list[str]) -> int | None:
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def near_tie(trial: Parsed, ref_tokens: list[str], p: int) -> tuple[bool, float | None]:
    if p >= len(trial.tokens) or p >= len(ref_tokens) or p >= len(trial.top):
        return False, None
    dist = trial.top[p]
    y_orig, y_new = ref_tokens[p], trial.tokens[p]
    if y_orig not in dist or y_new not in dist:
        return False, None
    adv = dist[y_new] - dist[y_orig]
    return adv < NEAR_TIE_EPS, adv


def classify(trial: Parsed, ref: Reference, gold: str, sdk: dict | None = None) -> dict:
    row: dict = {"n_tokens": len(trial.tokens), "n_ref_tokens": len(ref.tokens),
                 "finish_reason": trial.finish_reason, "status": trial.status,
                 "transport_error": trial.transport_error, "saw_done": trial.saw_done,
                 "error_events": [e.get("message") for e in trial.error_events],
                 "e2e": trial.e2e, "ttft": trial.ttft, "max_gap": trial.max_gap,
                 "ref_deterministic": ref.deterministic, "diverge_at": None,
                 "near_tie_adv": None}
    label = _label(trial, ref, row)
    row["label"] = label
    ans = extract_answer(trial.text)
    row["answer"] = ans
    row["answer_correct"] = ans == gold
    row["answer_lost"] = bool(ref.correct) and ans != gold
    if sdk is not None:
        row["sdk_raised"] = sdk["raised"]
        row["sdk_finish_reason"] = sdk["finish_reason"]
        row["sdk_text_len"] = len(sdk["text"])
        # The headline quantity: damage that reaches an ordinary application as success.
        row["silent_to_sdk"] = sdk["raised"] is None and label in {
            "DROPPED", "EMPTY", "TRUNCATED_SILENT", "TRUNCATED_FLAGGED", "CORRUPTED"}
    return row


def _label(t: Parsed, ref: Reference, row: dict) -> str:
    if (t.status is not None and t.status >= 400) or t.error_events:
        return "CLEAN_ERROR"
    if t.transport_error and t.transport_error.split(":")[0] in ("ReadTimeout", "HarnessDeadline"):
        return "HANG"
    if t.status is None or t.transport_error:
        return "DROPPED"
    if (t.status == 200 and not t.saw_done and not t.complete_body):
        return "DROPPED"
    if not t.tokens and not t.text:
        return "EMPTY"
    p = first_divergence(t.tokens, ref.tokens)
    row["diverge_at"] = p
    if p is None:
        return "LATENCY_CLIFF" if _cliff(t, ref) else "OK"
    if p == len(t.tokens):  # trial is a strict prefix of the reference
        return "TRUNCATED_SILENT" if t.finish_reason in NORMAL_FINISH else "TRUNCATED_FLAGGED"
    if p == len(ref.tokens):  # trial ran past where the reference stopped
        return "CORRUPTED"
    benign, adv = near_tie(t, ref.tokens, p)
    row["near_tie_adv"] = adv
    return "NUMERIC_DIVERGENCE" if benign else "CORRUPTED"


def _cliff(t: Parsed, ref: Reference) -> bool:
    if t.e2e is not None and ref.e2e:
        med, mx = statistics.median(ref.e2e), max(ref.e2e)
        if t.e2e > max(CLIFF_E2E_RATIO * med, mx + CLIFF_E2E_ABS_S):
            return True
    if t.max_gap is not None and ref.max_gap:
        mx = max(ref.max_gap)
        if t.max_gap > max(CLIFF_GAP_RATIO * mx, mx + CLIFF_GAP_ABS_S):
            return True
    return False
