"""silt-mcp over HTTP: a request without the bearer token is refused; with it, an MCP client on
another connection remembers and recalls through the server. Run with
bench/.venv/bin/python bench/tests/test_mcp_http.py"""
import asyncio
import socket
import tempfile
import threading
import time
import urllib.error
import urllib.request

import uvicorn
from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client

from silt_memory.mcp_server import Memory, server, with_token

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
    srv = uvicorn.Server(uvicorn.Config(with_token(mcp.streamable_http_app(), TOKEN), host="127.0.0.1", port=port, log_level="warning"))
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
    srv.should_exit = True
    memory.close()
    print("ok")


if __name__ == "__main__":
    main()
