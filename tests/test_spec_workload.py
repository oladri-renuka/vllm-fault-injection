import glob
import json

import pytest

from vfault.spec import (Experiment, Fault, Trigger, Workload, load_experiment,
                         parse_engine_id, request_id, validate)
from vfault.workload import build, extract_answer, gold_answer


def test_all_catalogue_specs_load():
    paths = sorted(glob.glob("configs/faults/*.json"))
    assert len(paths) >= 20
    ids = [load_experiment(p).id for p in paths]
    assert len(ids) == len(set(ids))


def test_request_id_roundtrip_through_vllm_engine_id_format():
    rid = request_id("F01_engine_sigkill_stream", "t", 4, 3)
    # vLLM 0.33.0: "chatcmpl-" + X-Request-Id, then "-" + random_uuid()[:8]
    engine_id = f"chatcmpl-{rid}-{'9f3a01bc'}"
    assert parse_engine_id(engine_id) == ("F01_engine_sigkill_stream", "t", 4, 3)
    assert parse_engine_id(f"chatcmpl-{rid}") is None  # no engine suffix: not ours
    assert parse_engine_id("chatcmpl-0123") is None


def test_validation_rejects_unreachable_and_unknown():
    with pytest.raises(ValueError):
        validate(Experiment(id="x", title="", hypothesis="", fault=Fault("nope")))
    with pytest.raises(ValueError):  # trigger at max_tokens can never fire
        validate(Experiment(id="x", title="", hypothesis="",
                            fault=Fault("engine_sigkill", Trigger(0, 256)),
                            workload=Workload(max_tokens=256)))
    with pytest.raises(ValueError):
        validate(Experiment(id="x", title="", hypothesis="",
                            fault=Fault("engine_sigkill", Trigger(9, 5))))  # only 8 requests
    with pytest.raises(ValueError):
        validate(Experiment(id="bad-id", title="", hypothesis="", fault=Fault("none")))


def test_digest_changes_with_any_field():
    a = Experiment(id="x", title="", hypothesis="", fault=Fault("none"))
    b = Experiment(id="x", title="", hypothesis="", fault=Fault("none"),
                   workload=Workload(seed=1))
    assert a.digest() != b.digest()


@pytest.fixture
def gsm(tmp_path):
    def row(q, a):
        return json.dumps({"question": q, "answer": a})
    (tmp_path / "train.jsonl").write_text("\n".join(
        row(f"train q{i}?", f"step {i}\n#### {i}") for i in range(10)))
    (tmp_path / "test.jsonl").write_text("\n".join(
        row(f"test q{i}?", f"work\n#### {i},000") for i in range(50)))
    return tmp_path


def test_workload_is_a_pure_function_of_seed(gsm):
    a, b = build(gsm, 8, 3, seed=7), build(gsm, 8, 3, seed=7)
    assert [i.prompt for i in a] == [i.prompt for i in b]
    assert [i.test_row for i in build(gsm, 8, 3, seed=8)] != [i.test_row for i in a]


def test_prompt_format_and_gold(gsm):
    it = build(gsm, 1, 2, seed=0)[0]
    assert it.prompt.startswith("Question: train q0?\nAnswer: step 0\n#### 0\n\n"
                                "Question: train q1?")
    assert it.prompt.endswith("\nAnswer:")
    assert it.gold == str(it.test_row * 1000)


def test_answer_extraction():
    assert gold_answer("blah\n#### 1,234") == "1234"
    assert extract_answer("so 3 + 4 = 7.\n#### 7") == "7"
    assert extract_answer("the total is $18.00") == "18"
    assert extract_answer("no number") is None
    assert extract_answer("#### -2.50") == "-2.5"
