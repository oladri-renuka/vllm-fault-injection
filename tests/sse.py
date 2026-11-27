"""Build wire-format responses shaped like vLLM 0.33.0's OpenAI chat server output.

Shapes follow chat_completion/serving.py: chunks are `data: <json>\\n\\n`, an error is
an ErrorResponse JSON ({"error": {...}}) sent as a data chunk, and the generator always
ends with `data: [DONE]\\n\\n` (serving.py:503-507). Tokens use the
return_tokens_as_token_ids format "token_id:<n>".
"""

import base64
import json

from vfault.client import Recording


def tok(i: int) -> str:
    return f"token_id:{i}"


def token_chunk(i: int, text: str, top: dict[int, float] | None = None, finish=None) -> dict:
    top = top or {i: -0.01}
    return {"id": "chatcmpl-x", "object": "chat.completion.chunk", "created": 1, "model": "model",
            "choices": [{"index": 0, "delta": {"content": text},
                         "logprobs": {"content": [{
                             "token": tok(i), "logprob": top.get(i, -0.01), "bytes": None,
                             "top_logprobs": [{"token": tok(t), "logprob": lp}
                                              for t, lp in top.items()]}]},
                         "finish_reason": finish}]}


def role_chunk() -> dict:
    return {"id": "chatcmpl-x", "object": "chat.completion.chunk", "created": 1, "model": "model",
            "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""},
                         "logprobs": None, "finish_reason": None}]}


def finish_chunk(reason: str) -> dict:
    return {"id": "chatcmpl-x", "object": "chat.completion.chunk", "created": 1, "model": "model",
            "choices": [{"index": 0, "delta": {}, "logprobs": None, "finish_reason": reason}]}


def error_obj(msg="The server had an error while processing your request.", code=500) -> dict:
    return {"error": {"message": msg, "type": "InternalServerError", "param": None, "code": code}}


def frame(obj) -> bytes:
    return b"data: " + (obj if isinstance(obj, bytes) else json.dumps(obj).encode()) + b"\n\n"


def stream_rec(frames: list[bytes], *, dt=0.05, exc: tuple[str, str] | None = None,
               status=200, start=0.1) -> Recording:
    rec = Recording(request_id="r", index=0, stream=True, t_send=0.0, status=status,
                    headers={"content-type": "text/event-stream; charset=utf-8"})
    t = start
    for f in frames:
        rec.chunks.append((t, base64.b64encode(f).decode()))
        t += dt
    if exc:
        rec.exc_type, rec.exc_msg, rec.t_exc = exc[0], exc[1], t
    rec.t_end = t
    return rec


def tokens_frames(ids: list[int], tops: dict[int, dict] | None = None, finish="stop",
                  done=True) -> list[bytes]:
    tops = tops or {}
    fr = [frame(role_chunk())]
    for pos, i in enumerate(ids):
        fr.append(frame(token_chunk(i, f" w{i}", tops.get(pos))))
    if finish is not None:
        fr.append(frame(finish_chunk(finish)))
    if done:
        fr.append(frame(b"[DONE]"))
    return fr


def json_rec(obj, status=200, e2e=1.0) -> Recording:
    rec = Recording(request_id="r", index=0, stream=False, t_send=0.0, status=status,
                    headers={"content-type": "application/json"})
    rec.chunks.append((e2e, base64.b64encode(json.dumps(obj).encode()).decode()))
    rec.t_end = e2e
    return rec


def completion(ids: list[int], finish="stop") -> dict:
    return {"id": "chatcmpl-x", "object": "chat.completion", "created": 1, "model": "model",
            "choices": [{"index": 0, "message": {"role": "assistant",
                                                 "content": "".join(f" w{i}" for i in ids)},
                         "logprobs": {"content": [{"token": tok(i), "logprob": -0.01, "bytes": None,
                                                   "top_logprobs": [{"token": tok(i),
                                                                     "logprob": -0.01}]}
                                                  for i in ids]},
                         "finish_reason": finish}],
            "usage": {"prompt_tokens": 10, "completion_tokens": len(ids), "total_tokens": 10 + len(ids)}}
