"""client.send() over a real TCP socket, against a server that misbehaves on purpose.

The server speaks HTTP/1.1 with chunked transfer encoding (what uvicorn uses for
vLLM's StreamingResponse) and can end the response three ways: properly, by closing
the socket mid-body (what a killed API-server process does), or by sending an error
chunk + [DONE] (what vLLM does when its engine dies).
"""

import asyncio
import json

import httpx
import pytest

from sse import error_obj, frame, tokens_frames
from vfault.classify import build_reference, classify
from vfault.client import parse, request_body, sdk_view, send

IDS = list(range(200, 230))


def chunked(b: bytes) -> bytes:
    return f"{len(b):x}\r\n".encode() + b + b"\r\n"


async def serve(mode: str):
    async def handle(reader, writer):
        req = await reader.readuntil(b"\r\n\r\n")
        n = int([l for l in req.split(b"\r\n") if l.lower().startswith(b"content-length")][0]
                .split(b":")[1])
        body = json.loads(await reader.readexactly(n))
        assert body["return_tokens_as_token_ids"] is True
        writer.write(b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream; charset=utf-8\r\n"
                     b"transfer-encoding: chunked\r\n\r\n")
        frames = tokens_frames(IDS) if mode == "ok" else tokens_frames(IDS[:12], finish=None,
                                                                        done=False)
        if mode == "error_chunk":
            frames += [frame(error_obj()), frame(b"[DONE]")]
        for f in frames:
            writer.write(chunked(f))
            await writer.drain()
            await asyncio.sleep(0.002)
        if mode in ("ok", "error_chunk"):
            writer.write(b"0\r\n\r\n")       # proper end of chunked body
            await writer.drain()
            writer.close()
        elif mode == "fin":
            writer.close()                   # FIN mid-body, no terminating chunk
        elif mode == "rst":
            writer.transport.abort()         # RST mid-body
    srv = await asyncio.start_server(handle, "127.0.0.1", 0)
    return srv, srv.sockets[0].getsockname()[1]


async def one(mode: str):
    srv, port = await serve(mode)
    seen = []
    async with httpx.AsyncClient() as c:
        rec = await send(c, f"http://127.0.0.1:{port}/v1/chat/completions", "vf-x-t0-r0", 0,
                         request_body("q", 64, True, 0), lambda i, n: seen.append(n))
    srv.close()
    await srv.wait_closed()
    return rec, seen


@pytest.fixture(scope="module")
def ref():
    rec, _ = asyncio.run(one("ok"))
    return build_reference([parse(rec), parse(rec)], "0")


def test_ok_stream_records_every_token(ref):
    rec, seen = asyncio.run(one("ok"))
    row = classify(parse(rec), ref, "0", sdk_view(rec))
    assert row["label"] == "OK" and seen[-1] == len(IDS)
    assert seen == sorted(seen)  # the external-trigger counter is monotone


@pytest.mark.parametrize("mode", ["fin", "rst"])
def test_connection_killed_mid_body(ref, mode):
    rec, seen = asyncio.run(one(mode))
    assert rec.exc_type is not None, "a cut chunked body must surface as a transport error"
    row = classify(parse(rec), ref, "0", sdk_view(rec))
    assert row["label"] == "DROPPED" and row["n_tokens"] == 12 and seen[-1] == 12
    assert row["sdk_raised"] is not None


def test_engine_death_pattern_is_clean_error(ref):
    rec, _ = asyncio.run(one("error_chunk"))
    row = classify(parse(rec), ref, "0", sdk_view(rec))
    assert rec.exc_type is None and row["label"] == "CLEAN_ERROR" and row["sdk_raised"] == "APIError"
