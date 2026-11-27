"""Classifier + SDK-replay tests on wire-format responses shaped like vLLM's."""

import pytest

from sse import (completion, error_obj, frame, json_rec, stream_rec, token_chunk,
                 tokens_frames, role_chunk)
from vfault.classify import build_reference, classify
from vfault.client import parse, sdk_view

REF_IDS = list(range(100, 140))  # a 40-token fault-free answer
GOLD = "0"


@pytest.fixture
def ref():
    runs = [parse(stream_rec(tokens_frames(REF_IDS))) for _ in range(3)]
    return build_reference(runs, GOLD)


def run(rec, ref):
    return classify(parse(rec), ref, GOLD, sdk_view(rec))


def test_baseline_is_ok_and_deterministic(ref):
    assert ref.deterministic
    row = run(stream_rec(tokens_frames(REF_IDS)), ref)
    assert row["label"] == "OK" and row["sdk_raised"] is None and not row["silent_to_sdk"]


def test_error_chunk_then_done_is_clean_error_and_sdk_raises(ref):
    # vLLM's pattern when the engine dies mid-stream: an {"error"} data chunk, then [DONE].
    fr = tokens_frames(REF_IDS[:32], finish=None, done=False)
    fr += [frame(error_obj()), frame(b"[DONE]")]
    row = run(stream_rec(fr), ref)
    assert row["label"] == "CLEAN_ERROR"
    assert row["sdk_raised"] is not None
    assert not row["silent_to_sdk"]


def test_clean_eof_without_done_is_dropped_and_silent_to_sdk(ref):
    # Connection closed cleanly mid-stream (no [DONE], no transport error).
    fr = tokens_frames(REF_IDS[:32], finish=None, done=False)
    row = run(stream_rec(fr), ref)
    assert row["label"] == "DROPPED"
    # The SDK's stream iterator just ends: an application sees a short answer.
    assert row["sdk_raised"] is None and row["silent_to_sdk"]


def test_transport_error_is_dropped_and_sdk_raises(ref):
    fr = tokens_frames(REF_IDS[:32], finish=None, done=False)
    rec = stream_rec(fr, exc=("RemoteProtocolError",
                              "peer closed connection without sending complete message body"))
    row = run(rec, ref)
    assert row["label"] == "DROPPED"
    assert row["sdk_raised"] in ("APIConnectionError", "RemoteProtocolError")


def test_abort_finish_is_flagged_truncation_silent_to_sdk(ref):
    row = run(stream_rec(tokens_frames(REF_IDS[:32], finish="abort")), ref)
    assert row["label"] == "TRUNCATED_FLAGGED"
    assert row["sdk_finish_reason"] == "abort" and row["sdk_raised"] is None
    assert row["silent_to_sdk"]


def test_prefix_with_stop_is_silent_truncation(ref):
    row = run(stream_rec(tokens_frames(REF_IDS[:20], finish="stop")), ref)
    assert row["label"] == "TRUNCATED_SILENT" and row["diverge_at"] == 20


def test_prefix_with_missing_finish_reason_is_silent_truncation(ref):
    row = run(stream_rec(tokens_frames(REF_IDS[:20], finish=None)), ref)
    assert row["label"] == "TRUNCATED_SILENT"


def test_empty_200(ref):
    row = run(stream_rec(tokens_frames([], finish="stop")), ref)
    assert row["label"] == "EMPTY" and row["silent_to_sdk"]


def test_near_tie_divergence_is_benign(ref):
    ids = REF_IDS[:10] + [999] + REF_IDS[11:]
    # At position 10 the trial picked 999 over the reference token 110 by 0.02 nats.
    tops = {10: {999: -0.70, 110: -0.72}}
    row = run(stream_rec(tokens_frames(ids, tops)), ref)
    assert row["label"] == "NUMERIC_DIVERGENCE" and row["diverge_at"] == 10
    assert row["near_tie_adv"] == pytest.approx(0.02)


def test_confident_divergence_is_corrupted(ref):
    ids = REF_IDS[:10] + [999] + REF_IDS[11:]
    tops = {10: {999: -0.01, 110: -6.0}}
    row = run(stream_rec(tokens_frames(ids, tops)), ref)
    assert row["label"] == "CORRUPTED"


def test_divergence_with_reference_token_outside_topn_is_corrupted(ref):
    ids = REF_IDS[:10] + [999] + REF_IDS[11:]
    row = run(stream_rec(tokens_frames(ids, {10: {999: -0.01}})), ref)
    assert row["label"] == "CORRUPTED" and row["near_tie_adv"] is None


def test_overrun_past_reference_is_corrupted(ref):
    row = run(stream_rec(tokens_frames(REF_IDS + [5, 6])), ref)
    assert row["label"] == "CORRUPTED" and row["diverge_at"] == len(REF_IDS)


def test_latency_cliff_on_identical_tokens(ref):
    # Same tokens, but a 12 s silence between two chunks (baseline gap is 0.05 s).
    rec = stream_rec(tokens_frames(REF_IDS))
    t, b = rec.chunks[20]
    rec.chunks = rec.chunks[:20] + [(t + 12.0 + (ct - t), cb) for ct, cb in rec.chunks[20:]]
    rec.t_end += 12.0
    row = run(rec, ref)
    assert row["label"] == "LATENCY_CLIFF" and row["max_gap"] > 12.0


def test_http_500_nonstream_is_clean_error_and_sdk_raises(ref):
    row = run(json_rec(error_obj(), status=500), ref)
    assert row["label"] == "CLEAN_ERROR"
    assert row["sdk_raised"] == "InternalServerError"


def test_nonstream_ok_and_truncated(ref):
    assert run(json_rec(completion(REF_IDS)), ref)["label"] == "OK"
    row = run(json_rec(completion(REF_IDS[:25], finish="abort")), ref)
    assert row["label"] == "TRUNCATED_FLAGGED" and row["silent_to_sdk"]


def test_nonstream_cut_body_is_dropped(ref):
    rec = json_rec(completion(REF_IDS))
    import base64
    t, b = rec.chunks[0]
    rec.chunks = [(t, base64.b64encode(base64.b64decode(b)[:200]).decode())]
    rec.exc_type, rec.exc_msg = "RemoteProtocolError", "incomplete body"
    row = run(rec, ref)
    assert row["label"] == "DROPPED" and row["sdk_raised"] is not None


def test_no_response_at_all_is_dropped(ref):
    from vfault.client import Recording
    rec = Recording(request_id="r", index=0, stream=True, t_send=0.0, exc_type="ConnectError",
                    exc_msg="All connection attempts failed", t_end=0.01)
    row = run(rec, ref)
    assert row["label"] == "DROPPED" and row["sdk_raised"] == "APIConnectionError"


def test_read_timeout_is_hang(ref):
    fr = tokens_frames(REF_IDS[:5], finish=None, done=False)
    row = run(stream_rec(fr, exc=("ReadTimeout", "timed out")), ref)
    assert row["label"] == "HANG"


def test_nondeterministic_baseline_is_reported():
    a = parse(stream_rec(tokens_frames([1, 2, 3])))
    b = parse(stream_rec(tokens_frames([1, 2, 4])))
    r = build_reference([a, a, b], GOLD)
    assert not r.deterministic and r.tokens == ["token_id:1", "token_id:2", "token_id:3"]


def test_ttft_is_time_of_first_token_chunk_not_role_chunk(ref):
    p = parse(stream_rec(tokens_frames(REF_IDS), start=0.5, dt=0.1))
    assert p.ttft == pytest.approx(0.6)  # role chunk at 0.5, first token chunk at 0.6


def test_sse_frame_split_across_tcp_chunks(ref):
    # A token frame broken across two network reads must still parse as one token.
    import base64
    whole = frame(token_chunk(REF_IDS[0], " w"))
    rec = stream_rec([frame(role_chunk()), whole[:30], whole[30:]] +
                     [frame(token_chunk(i, " w")) for i in REF_IDS[1:]] +
                     [frame(b"[DONE]")])
    p = parse(rec)
    assert len(p.tokens) == len(REF_IDS) and p.saw_done
