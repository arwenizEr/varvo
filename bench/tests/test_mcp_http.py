"""varvo-mcp over HTTP: a request without the bearer token is refused; with it, an MCP client on
another connection remembers and recalls through the server. Run with
bench/.venv/bin/python bench/tests/test_mcp_http.py"""
import asyncio
import json
import socket
import tempfile
import threading
import time
import urllib.error
import urllib.request

import uvicorn
from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client

from varvo.mcp_server import Memory, read_tokens, server, with_metrics, with_token

TOKEN = "test-token-0123456789abcdef"


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


async def client(url):
    async with streamablehttp_client(url, headers={"Authorization": f"Bearer {TOKEN}"}) as (r, w, _):
        async with ClientSession(r, w) as s:
            await s.initialize()
            await s.call_tool("remember", {"text": "The deploy runs every Friday at noon"})
            got = await s.call_tool("recall", {"query": "when does the deploy run", "k": 1})
            return got.content[0].text


def main():
    memory = Memory.open(tempfile.mkdtemp() + "/s")
    mcp = server(memory)
    port = free_port()
    mcp.settings.host, mcp.settings.port = "127.0.0.1", port
    srv = uvicorn.Server(uvicorn.Config(with_token(with_metrics(mcp.streamable_http_app(), memory), TOKEN), host="127.0.0.1", port=port, log_level="warning"))
    threading.Thread(target=srv.run, daemon=True).start()
    while not srv.started:
        time.sleep(0.05)
    url = f"http://127.0.0.1:{port}/mcp"
    try:
        urllib.request.urlopen(urllib.request.Request(url, data=b"{}", headers={"content-type": "application/json"}))
        raise AssertionError("a request without the token was answered")
    except urllib.error.HTTPError as e:
        assert e.code == 401, e.code
    assert "Friday at noon" in asyncio.run(client(url))
    # the meter for a monitoring system, behind the same token
    metrics = f"http://127.0.0.1:{port}/metrics"
    try:
        urllib.request.urlopen(metrics)
        raise AssertionError("metrics without the token were answered")
    except urllib.error.HTTPError as e:
        assert e.code == 401, e.code
    r = urllib.request.urlopen(urllib.request.Request(metrics, headers={"authorization": f"Bearer {TOKEN}"}))
    assert r.headers["content-type"].startswith("text/plain; version=0.0.4")
    text = r.read().decode()
    for line in ("varvo_recalls_total 1", "varvo_memories_written_total 1", "varvo_memories 1", 'varvo_recall_seconds_bucket{le="+Inf"} 1'):
        assert line in text.splitlines(), (line, text)
    srv.should_exit = True
    memory.close()
    print("ok")


async def as_agent(url, token, calls):
    """Runs `calls` [(tool, args)] in one session with `token`; each result's text, or "ERROR: ..."."""
    out = []
    async with streamablehttp_client(url, headers={"Authorization": f"Bearer {token}"}) as (r, w, _):
        async with ClientSession(r, w) as s:
            await s.initialize()
            for tool, args in calls:
                res = await s.call_tool(tool, args)
                out.append(("ERROR: " if res.isError else "") + (res.content[0].text if res.content else ""))
    return out


def agent_tokens():
    """VARVO_MCP_TOKENS: each token speaks for its agent; another agent can't rewrite or delete
    that agent's memory; a read-only token can't write."""
    path = tempfile.mkdtemp() + "/tokens"
    A, B, C = "a" * 20, "b" * 20, "c" * 20
    with open(path, "w") as f:
        f.write(f"# agents\nplanner {A}\n\ncritic {B}\nviewer {C} read-only\n")
    tokens = read_tokens(path)
    assert tokens == {A: ("planner", False), B: ("critic", False), C: ("viewer", True)}
    for bad in ("planner short\n", "x " + A + " rw\n", f"x {A}\ny {A}\n", "# none\n"):
        with open(path, "w") as f:
            f.write(bad)
        try:
            read_tokens(path)
            raise AssertionError(f"accepted {bad!r}")
        except SystemExit:
            pass
    memory = Memory.open(tempfile.mkdtemp() + "/s")
    mcp = server(memory, tokens=tokens)
    port = free_port()
    mcp.settings.host, mcp.settings.port = "127.0.0.1", port
    srv = uvicorn.Server(uvicorn.Config(with_token(with_metrics(mcp.streamable_http_app(), memory), list(tokens)), host="127.0.0.1", port=port, log_level="warning"))
    threading.Thread(target=srv.run, daemon=True).start()
    while not srv.started:
        time.sleep(0.05)
    url = f"http://127.0.0.1:{port}/mcp"
    (mid,) = asyncio.run(as_agent(url, A, [("remember", {"text": "The release is on Friday"})]))
    assert json.loads(memory.store.get(mid)["provenance"])["agent"] == "planner", "the token's agent marks the memory"
    upd, gone = asyncio.run(as_agent(url, B, [("update", {"memory_id": mid, "text": "The release is on Monday"}), ("forget", {"memory_id": mid})]))
    assert upd.startswith("not changed") and gone.startswith("ERROR") and "planner" in gone, (upd, gone)
    wrote, found = asyncio.run(as_agent(url, C, [("remember", {"text": "something"}), ("recall", {"query": "when is the release", "k": 1})]))
    assert wrote.startswith("ERROR") and "only read" in wrote and "Friday" in found, (wrote, found)
    (ok,) = asyncio.run(as_agent(url, A, [("forget", {"memory_id": mid})]))
    assert ok.startswith("forgotten"), ok
    try:
        urllib.request.urlopen(urllib.request.Request(url, data=b"{}", headers={"content-type": "application/json", "Authorization": "Bearer " + "d" * 20}))
        raise AssertionError("an unlisted token was answered")
    except urllib.error.HTTPError as e:
        assert e.code == 401, e.code
    srv.should_exit = True
    memory.close()
    print("ok tokens")


if __name__ == "__main__":
    main()
    agent_tokens()
