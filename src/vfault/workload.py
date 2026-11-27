"""Deterministic workload built from real GSM8K problems.

Why GSM8K: every request has a ground-truth numeric answer, so beyond token-level
comparison with the fault-free baseline we can say whether a damaged response
still carries the right answer (a truncated chain of thought usually loses the
final "#### N" line). GRIEF (arXiv 2605.11202) used GSM8K for the same reason.

Source: github.com/openai/grade-school-math @ 3101c7d5 (the dataset's official
repo). scripts/setup_cluster.sh downloads it and verifies the git blob hashes below.

Prompt format: k-shot "Question/Answer" exemplars taken in file order from the
train split, the format lm-evaluation-harness uses for gsm8k. More shots means a
longer shared prefix, which is the knob that turns a workload into KV-cache
pressure without changing what is being asked.
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass
from pathlib import Path

GSM8K_COMMIT = "3101c7d5072418e28b9008a6636bde82a006892c"
GSM8K_BLOBS = {  # git blob sha1 of each file at that commit (GitHub contents API)
    "train.jsonl": "7d97154b91aef28d01c3301741c81ce90039a4b1",
    "test.jsonl": "e4c2ff4942b9a78bd74f04141224c11e28d12dc9",
}

_ANSWER_RE = re.compile(r"####\s*(-?[\d,]*\.?\d+)")
_LAST_NUM_RE = re.compile(r"-?\d[\d,]*\.?\d*")


@dataclass(frozen=True)
class Item:
    index: int          # position inside the workload (0..n-1)
    test_row: int       # row in GSM8K test.jsonl, for traceability
    prompt: str
    gold: str           # normalized gold answer


def _read_jsonl(p: Path) -> list[dict]:
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]


def normalize_number(s: str) -> str:
    s = s.replace(",", "").strip().rstrip(".")
    try:
        f = float(s)
    except ValueError:
        return s
    return str(int(f)) if f == int(f) else str(f)


def gold_answer(answer_field: str) -> str:
    m = _ANSWER_RE.search(answer_field)
    if not m:
        raise ValueError("GSM8K answer without '####' marker")
    return normalize_number(m.group(1))


def extract_answer(text: str) -> str | None:
    """Prefer the '#### N' marker the exemplars teach; else the last number."""
    m = _ANSWER_RE.search(text)
    if m:
        return normalize_number(m.group(1))
    nums = _LAST_NUM_RE.findall(text)
    return normalize_number(nums[-1]) if nums else None


def build(data_dir: str | Path, n_requests: int, shots: int, seed: int) -> list[Item]:
    data_dir = Path(data_dir)
    train = _read_jsonl(data_dir / "train.jsonl")
    test = _read_jsonl(data_dir / "test.jsonl")
    if shots > len(train):
        raise ValueError("more shots than train examples")
    header = "".join(f"Question: {ex['question']}\nAnswer: {ex['answer']}\n\n"
                     for ex in train[:shots])
    rows = random.Random(seed).sample(range(len(test)), n_requests)
    return [Item(index=i, test_row=r,
                 prompt=f"{header}Question: {test[r]['question']}\nAnswer:",
                 gold=gold_answer(test[r]["answer"]))
            for i, r in enumerate(rows)]
