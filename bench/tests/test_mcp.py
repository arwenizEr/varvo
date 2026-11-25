"""The MCP server's tools, through the MCP layer, with a stand-in embedder (no model download):
run with bench/.venv/bin/python bench/tests/test_mcp.py"""
import asyncio
import hashlib
import tempfile

from silt_memory.mcp_server import Memory, server


def embed(text):
    """Words hashed into 64 dims: texts sharing words point the same way."""
    v = [0.0] * 64
    for w in text.lower().split():
        v[hashlib.sha256(w.strip(".,?").encode()).digest()[0] % 64] += 1.0
    return v


def call(mcp, name, args):
    """A tool's structured result, as an MCP client receives it."""
    _, structured = asyncio.run(mcp.call_tool(name, args))
    return structured["result"] if set(structured) == {"result"} else structured


def main():
    path = tempfile.mkdtemp() + "/s"
    memory = Memory(path, embed, embed, model="stand-in")
    mcp = server(memory)
    assert {t.name for t in asyncio.run(mcp.list_tools())} == {"remember", "recall", "forget", "sleep"}

    vault = call(mcp, "remember", {"text": "The vault code is zx4471", "importance": 2, "keep": ["zx4471"]})
    call(mcp, "remember", {"text": "Maya prefers tea over coffee"})
    call(mcp, "remember", {"text": "The deploy runs every Friday at noon"})
    hits = call(mcp, "recall", {"query": "what is the vault code?", "k": 2})
    assert hits[0]["id"] == vault and hits[0]["text"] == "The vault code is zx4471", hits
    assert hits[0]["trust"] == 2, "an MCP client writes as the agent: trust at most 2"

    call(mcp, "forget", {"memory_id": vault})
    hits = call(mcp, "recall", {"query": "what is the vault code?", "k": 3})
    assert all(h["id"] != vault for h in hits), "forgotten at once"
    memory.close()

    # a store made with one model is refused under another
    try:
        Memory(path, lambda t: [0.0] * 32, lambda t: [0.0] * 32, model="other")
        raise AssertionError("opened with the wrong model")
    except ValueError as e:
        assert "stand-in" in str(e)
    print("ok")


if __name__ == "__main__":
    main()
