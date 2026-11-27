"""HTTP client that records exactly what came over the wire, then interprets it twice.

1. raw view: our own SSE / JSON parse of the recorded bytes (ground truth).
2. SDK view: the *same bytes* replayed through the official `openai` Python SDK via
   an httpx.MockTransport, including any transport exception at the same point.
   This answers "what does an ordinary application see?" without a second live
   request, so the two views can never disagree because of timing.

Requests ask for logprobs with `return_tokens_as_token_ids` (a vLLM extension,
chat_completion/protocol.py:428), so every generated token comes back as
"token_id:<n>". Token-level comparison with the baseline is then exact, and the
top-5 alternatives at each position allow GRIEF's first-divergence near-tie test.
"""

from __future__ import annotations

import asyncio
import base64
import json
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable

import httpx

TOP_LOGPROBS = 5
STOP = ["\n\nQuestion:"]  # the next few-shot turn; GSM8K exemplars are separated this way


def request_body(prompt: str, max_tokens: int, stream: bool, seed: int) -> dict:
    body = {
        "model": "model",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "seed": seed,
        "stop": STOP,
        "stream": stream,
        "logprobs": True,
        "top_logprobs": TOP_LOGPROBS,
        "return_tokens_as_token_ids": True,
    }
    if stream:
        body["stream_options"] = {"include_usage": True}
    return body


@dataclass
class Recording:
    request_id: str
    index: int
    stream: bool
    t_send: float                      # monotonic
    status: int | None = None
    headers: dict[str, str] = field(default_factory=dict)
    chunks: list[tuple[float, str]] = field(default_factory=list)  # (t since send, b64 bytes)
    exc_type: str | None = None        # httpx exception class name, if the transfer failed
    exc_msg: str | None = None
    t_exc: float | None = None
    t_end: float | None = None
    tokens_seen_at_fire: int | None = None  # set by an external injector, if one fired

    def raw_bytes(self) -> list[bytes]:
        return [base64.b64decode(b) for _, b in self.chunks]

    def to_json(self) -> dict:
        return asdict(self)


def _count_tokens_in_events(buf: bytearray) -> tuple[int, bytearray]:
    """Consume complete SSE events from buf, return #tokens they carried."""
    n = 0
    while True:
        cut = buf.find(b"\n\n")
        if cut < 0:
            return n, buf
        event, buf = bytes(buf[:cut]), buf[cut + 2:]
        for line in event.split(b"\n"):
            if not line.startswith(b"data: ") or line[6:].strip() == b"[DONE]":
                continue
            try:
                obj = json.loads(line[6:])
            except json.JSONDecodeError:
                continue
            for ch in obj.get("choices") or []:
                lp = ch.get("logprobs") or {}
                n += len(lp.get("content") or [])


async def send(client: httpx.AsyncClient, url: str, rid: str, index: int, body: dict,
               on_tokens: Callable[[int, int], None] | None = None) -> Recording:
    rec = Recording(request_id=rid, index=index, stream=body["stream"], t_send=time.monotonic())
    tokens = 0
    sse_buf = bytearray()
    try:
        async with client.stream("POST", url, json=body, headers={"X-Request-Id": rid}) as r:
            rec.status = r.status_code
            rec.headers = {k: v for k, v in r.headers.items()
                           if k.lower() in ("content-type", "content-length", "transfer-encoding")}
            async for raw in r.aiter_raw():
                rec.chunks.append((time.monotonic() - rec.t_send, base64.b64encode(raw).decode()))
                if rec.stream and on_tokens is not None:
                    sse_buf.extend(raw)
                    n, sse_buf = _count_tokens_in_events(sse_buf)
                    if n:
                        tokens += n
                        on_tokens(index, tokens)
    except (httpx.HTTPError, OSError) as e:  # transport-level failure: keep what we got
        rec.exc_type, rec.exc_msg = type(e).__name__, str(e)
        rec.t_exc = time.monotonic() - rec.t_send
    except asyncio.CancelledError:
        rec.exc_type, rec.exc_msg = "HarnessDeadline", "request exceeded the trial deadline"
        rec.t_exc = time.monotonic() - rec.t_send
    rec.t_end = time.monotonic() - rec.t_send
    return rec


# ----------------------------------------------------------------------------- raw view

@dataclass
class Parsed:
    status: int | None
    transport_error: str | None
    saw_done: bool                     # streaming: got "data: [DONE]"
    complete_body: bool                # non-streaming: body parsed as a full JSON document
    error_events: list[dict]           # {"error": ...} objects, in-stream or as the body
    tokens: list[str]                  # "token_id:<n>" per generated token
    top: list[dict[str, float]]        # per position: top-5 token -> logprob
    text: str
    finish_reason: str | None
    usage: dict | None
    ttft: float | None
    e2e: float | None
    max_gap: float | None              # largest silence between chunks after the first token


def _error_of(obj: Any) -> dict | None:
    if not isinstance(obj, dict):
        return None
    if isinstance(obj.get("error"), dict):
        return obj["error"]
    if obj.get("object") == "error":  # older vLLM ErrorResponse shape
        return obj
    return None


def _take_logprobs(lp: dict | None, tokens: list, top: list) -> None:
    for entry in (lp or {}).get("content") or []:
        tokens.append(entry["token"])
        top.append({t["token"]: t["logprob"] for t in entry.get("top_logprobs") or []})


def parse(rec: Recording) -> Parsed:
    data = b"".join(rec.raw_bytes())
    tokens: list[str] = []
    top: list[dict[str, float]] = []
    text, finish, usage, errors = "", None, None, []
    saw_done = complete = False
    ttft = None
    if rec.stream and rec.status == 200:
        # Recover per-event timing: a token's time is the time of the chunk that completed it.
        offsets, pos = [], 0
        for t, b in rec.chunks:
            pos += len(base64.b64decode(b))
            offsets.append((pos, t))
        cursor = 0
        for event in data.split(b"\n\n"):
            end = cursor + len(event)
            cursor = end + 2
            for line in event.split(b"\n"):
                if not line.startswith(b"data: "):
                    continue
                payload = line[6:].strip()
                if payload == b"[DONE]":
                    saw_done = True
                    continue
                try:
                    obj = json.loads(payload)
                except json.JSONDecodeError:
                    continue  # a frame cut off by a dropped connection
                if (err := _error_of(obj)) is not None:
                    errors.append(err)
                    continue
                if obj.get("usage"):
                    usage = obj["usage"]
                for ch in obj.get("choices") or []:
                    before = len(tokens)
                    _take_logprobs(ch.get("logprobs"), tokens, top)
                    text += (ch.get("delta") or {}).get("content") or ""
                    if ch.get("finish_reason") is not None:
                        finish = ch["finish_reason"]
                    if ttft is None and len(tokens) > before:
                        ttft = next(t for p, t in offsets if p >= end)
    elif rec.status is not None:
        try:
            obj = json.loads(data)
            complete = True
        except json.JSONDecodeError:
            obj = None
        if (err := _error_of(obj)) is not None:
            errors.append(err)
        elif isinstance(obj, dict) and obj.get("choices"):
            ch = obj["choices"][0]
            _take_logprobs(ch.get("logprobs"), tokens, top)
            text = (ch.get("message") or {}).get("content") or ""
            finish = ch.get("finish_reason")
            usage = obj.get("usage")
            ttft = rec.chunks[0][0] if rec.chunks else None
    times = [t for t, _ in rec.chunks]
    gaps = [b - a for a, b in zip(times, times[1:])] if ttft is not None else []
    return Parsed(status=rec.status,
                  transport_error=rec.exc_type and f"{rec.exc_type}: {rec.exc_msg}",
                  saw_done=saw_done, complete_body=complete, error_events=errors,
                  tokens=tokens, top=top, text=text, finish_reason=finish, usage=usage,
                  ttft=ttft, e2e=rec.t_end, max_gap=max(gaps) if gaps else None)


# ----------------------------------------------------------------------------- SDK view

class _ReplayStream(httpx.SyncByteStream):
    def __init__(self, chunks: list[bytes], exc: Exception | None):
        self._chunks, self._exc = chunks, exc

    def __iter__(self):
        yield from self._chunks
        if self._exc is not None:
            raise self._exc


def _rebuild_exc(rec: Recording, request: httpx.Request) -> Exception | None:
    if rec.exc_type is None:
        return None
    cls = getattr(httpx, rec.exc_type, None)
    if isinstance(cls, type) and issubclass(cls, httpx.TransportError):
        return cls(rec.exc_msg or "", request=request)
    return httpx.ReadError(rec.exc_msg or rec.exc_type, request=request)


def sdk_view(rec: Recording) -> dict:
    """Replay the recorded bytes through the real openai SDK (max_retries=0)."""
    import openai

    def handler(request: httpx.Request) -> httpx.Response:
        if rec.status is None:  # never got a response: connection-level failure
            raise _rebuild_exc(rec, request) or httpx.ConnectError("no response", request=request)
        return httpx.Response(rec.status, headers=rec.headers,
                              stream=_ReplayStream(rec.raw_bytes(), _rebuild_exc(rec, request)),
                              request=request)

    client = openai.OpenAI(base_url="http://replay.invalid/v1", api_key="replay", max_retries=0,
                           http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    out: dict[str, Any] = {"sdk_version": openai.__version__, "raised": None, "message": None,
                           "text": "", "finish_reason": None}
    try:
        kw = dict(model="model", messages=[{"role": "user", "content": "replay"}])
        if rec.stream:
            for chunk in client.chat.completions.create(stream=True, **kw):
                for ch in chunk.choices:
                    out["text"] += ch.delta.content or ""
                    if ch.finish_reason is not None:
                        out["finish_reason"] = ch.finish_reason
        else:
            resp = client.chat.completions.create(stream=False, **kw)
            out["text"] = resp.choices[0].message.content or ""
            out["finish_reason"] = resp.choices[0].finish_reason
    except Exception as e:  # noqa: BLE001 - recording *which* exception is the point
        out["raised"], out["message"] = type(e).__name__, str(e)[:300]
    finally:
        client.close()
    return out
