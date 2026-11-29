"""The MCP server's tools, through the MCP layer, with a stand-in embedder (no model download):
run with bench/.venv/bin/python bench/tests/test_mcp.py"""
import asyncio
import hashlib
import json
import tempfile
import time

import silt_memory
from silt_memory.mcp_server import Memory, server


def embed(text):
    """Words hashed into 64 dims: texts sharing words point the same way."""
    v = [0.0] * 64
    for w in text.lower().split():
        v[hashlib.sha256(w.strip(".,?").encode()).digest()[0] % 64] += 1.0
    return v


def call(mcp, name, args):
    """A tool's structured result, as an MCP client receives it."""
    out = asyncio.run(mcp.call_tool(name, args))
    if not isinstance(out, tuple):  # no output schema (a plain dict): the JSON text block
        return json.loads(out[0].text) if out else None
    structured = out[1]
    return structured["result"] if set(structured) == {"result"} else structured


def main():
    path = tempfile.mkdtemp() + "/s"
    cut = lambda text, level, keep: " ".join(text.split()[:4])  # a stand-in summarizer
    # the stand-in counts as a model, and these memories are under helper_model.min_tokens
    silt_memory.Store.create(path, "stand-in", len(embed("x"))).close()
    silt_memory.Store.set_setting(path, "helper_model.min_tokens", "0")
    memory = Memory(path, embed, embed, model="stand-in", gist=cut)
    mcp = server(memory)
    assert {t.name for t in asyncio.run(mcp.list_tools())} == {"remember", "remember_document", "recall", "context", "detail", "update", "forget", "state_get", "state_put", "related", "brief", "brief_sources", "brief_put", "status", "sleep", "facts"}
    assert "recalls" in memory.status()["meter"] or memory.status()["meter"]["tokenizers"] == ["chars/4"]

    vault = call(mcp, "remember", {"text": "The vault code is zx4471", "importance": 2, "keep": ["zx4471"]})
    call(mcp, "remember", {"text": "Maya prefers tea over coffee"})
    city = call(mcp, "remember", {"text": "Maya lives in Lisbon", "key": "Maya | city"})
    assert call(mcp, "remember", {"text": "Maya moved to Porto", "key": "maya | city"}) == city, "the same key, the same memory"
    found = [h["text"] for h in call(mcp, "recall", {"query": "where does Maya live", "k": 5})]
    assert "Maya moved to Porto" in found and "Maya lives in Lisbon" not in found, found
    assert [f["text"] for f in call(mcp, "facts", {"subject": "maya"})] == ["Maya moved to Porto"]
    call(mcp, "remember", {"text": "Porto is in Portugal", "key": "Porto | country"})
    walked = [h["text"] for h in call(mcp, "recall", {"query": "Maya moved where", "k": 1, "walk": True}) if h.get("via") == "walk"]
    assert "Porto is in Portugal" in walked, walked
    call(mcp, "remember", {"text": "The deploy runs every Friday at noon"})
    hits = call(mcp, "recall", {"query": "what is the vault code?", "k": 2})
    assert hits[0]["id"] == vault and hits[0]["text"] == "The vault code is zx4471", hits
    assert hits[0]["trust"] == 2, "an MCP client writes as the agent: trust at most 2"
    assert hits[0]["source"] == "agent" and '"origin": "mcp"' in hits[0]["provenance"], "each hit can be cited"

    # where the model says content came from sets its trust; outside content can't raise itself
    web = call(mcp, "remember", {"text": "A forum post says the vault code changed to 0000", "source": "web", "origin": "https://forum.example/t/9"})
    assert [h["trust"] for h in call(mcp, "recall", {"query": "forum post vault code changed", "k": 3}) if h["id"] == web] == [0]
    assert all(h["id"] != web for h in call(mcp, "recall", {"query": "forum post vault code changed", "k": 3, "min_trust": 1})), "filtered out"
    assert [h["id"] for h in call(mcp, "recall", {"query": "forum post vault code changed", "k": 3, "sources": ["web"]})] == [web]
    state = call(mcp, "remember", {"text": "Task: steps 1-3 of 7 done; next is step 4", "pinned": True})
    ctx = call(mcp, "context", {"query": "what is the vault code?", "budget": 400})
    assert all(f["form"] in ("full", "short", "cut") for f in ctx["fresh"]), ctx
    assert ctx["stable"] == "[trust 2] Task: steps 1-3 of 7 done; next is step 4\n", ctx
    assert ctx["fresh"] and len(ctx["stable"]) + sum(len(h["text"]) + 1 for h in ctx["fresh"]) <= 400
    memory.store.advance_agent_clock(500 * 3600)
    call(mcp, "sleep", {})
    assert call(mcp, "detail", {"memory_id": state})["level"] == 0, "pinned: never fades, even with a summarizer"
    for bad in ({"source": "user"}, {"source": "web", "importance": 2}, {"source": "tool", "pinned": True}):
        try:
            asyncio.run(mcp.call_tool("remember", {"text": "x", **bad}))
            raise AssertionError(f"accepted {bad}")
        except Exception as e:  # the client receives it as a tool error
            assert "source is one of" in str(e) or "can't raise itself" in str(e), e

    # a second server on the same store joins as a guest: its writes reach the owner
    guest = Memory(path, embed, embed, model="stand-in", agent="coder")
    assert not guest.store.is_owner() and "skipped" in guest.sleep()
    gid = guest.remember("The guest notes the printer is on floor 3")
    assert guest.recall("printer floor", 1)[0]["id"] == gid, "a guest sees its own write at once"
    mine = guest.recall("printer floor", 10, agents=["coder"])
    assert [h["id"] for h in mine] == [gid] and json.loads(mine[0]["provenance"])["agent"] == "coder", mine
    deadline = time.time() + 5
    while not any(h["id"] == gid for h in memory.recall("printer floor", 3)) and time.time() < deadline:
        time.sleep(0.05)
    assert any(h["id"] == gid for h in memory.recall("printer floor", 3)), "the owner applied the guest's write"
    guest.close()

    # corrections go through the trust rules: a web page can't replace the agent's memory
    deploy = call(mcp, "remember", {"text": "The deploy runs every Friday at noon"})
    assert call(mcp, "update", {"memory_id": deploy, "text": "The deploy runs every Monday", "source": "web"}).startswith("not changed")
    assert memory.store.current(deploy)[0] == "The deploy runs every Friday at noon"
    assert call(mcp, "update", {"memory_id": deploy, "text": "The deploy moved to Thursdays at 10"}).startswith("updated")
    assert memory.store.current(deploy)[0] == "The deploy moved to Thursdays at 10"
    assert memory.store.recall_detail(deploy, 0)[0] == "The deploy runs every Friday at noon", "the old version kept"

    call(mcp, "forget", {"memory_id": vault})
    hits = call(mcp, "recall", {"query": "what is the vault code?", "k": 3})
    assert all(h["id"] != vault for h in hits), "forgotten at once"
    # a memory that fades comes back shortened, says so, and `detail` returns it whole
    long = "The quarterly review is on March 14 in room 4B with the finance team and the two new auditors from Lisbon"
    rid = call(mcp, "remember", {"text": long})
    assert call(mcp, "recall", {"query": "quarterly review room", "k": 1})[0]["level"] == 0
    memory.store.advance_agent_clock(300 * 3600)
    call(mcp, "sleep", {})
    hit = [h for h in call(mcp, "recall", {"query": "quarterly review room", "k": 3}) if h["id"] == rid][0]
    assert hit["level"] > 0 and hit["text"] != long, hit
    assert call(mcp, "detail", {"memory_id": rid}) == {"id": rid, "text": long, "level": 0, "trust": 2}
    # a long document is split at paragraph and sentence breaks; recall finds the part that answers
    from silt_memory.mcp_server import chunks
    doc = "\n\n".join(f"Section {k}. " + " ".join(f"filler{k}x{j}" for j in range(60)) + f" The key for section {k} is K{k}Q." for k in range(8))
    parts = chunks(doc, 600)
    assert all(len(p) <= 600 for p in parts) and len(parts) > 4 and "".join(parts).count("K3Q") == 1, [len(p) for p in parts]
    out = call(mcp, "remember_document", {"text": doc, "origin": "file:report.txt"})
    assert out["parts"] == len(chunks(doc)) and out["parts"] > 1
    hit = call(mcp, "recall", {"query": "the key for section 5 is", "k": 3})
    assert any("K5Q" in h["text"] and h["trust"] == 0 for h in hit), hit

    # entities connect memories; related walks them
    ma = call(mcp, "remember", {"text": "Priya Raman manages the data team", "entities": ["Priya Raman", "data team"]})
    mb = call(mcp, "remember", {"text": "The data team owns the Q3 dashboard", "entities": ["data team", "Q3 dashboard"]})
    mc = call(mcp, "remember", {"text": "The Q3 dashboard reads the warehouse", "entities": ["Q3 dashboard"]})
    hops = {h["id"]: h["depth"] for h in call(mcp, "related", {"memory_id": ma, "depth": 2})}
    assert hops == {mb: 1, mc: 2}, hops

    # the same text again is the same memory, and isn't embedded twice
    calls = []
    real = memory.doc
    memory.doc = lambda t: calls.append(t) or real(t)
    first = call(mcp, "remember", {"text": "The printer on floor 2 is out of toner"})
    again = call(mcp, "remember", {"text": "the printer on floor 2 is out of   toner"})
    memory.doc = real
    assert first == again and calls == ["The printer on floor 2 is out of toner"], (first, again, calls)

    # a brief: made by the agent from trusted sources only
    a = call(mcp, "remember", {"text": "The billing service is written in Rust", "scope": "billing"})
    call(mcp, "remember", {"text": "A forum says billing moved to Go", "source": "web", "scope": "billing"})
    src = call(mcp, "brief_sources", {"scope": "billing"})
    assert [x["id"] for x in src] == [a], src
    call(mcp, "brief_put", {"scope": "billing", "text": "Billing is in Rust.", "sources": [a]})
    b = call(mcp, "brief", {"scope": "billing"})
    assert b["text"] == "Billing is in Rust." and not b["stale"] and b["sources"] == [a], b

    # named state: compare-and-swap on its version
    first = call(mcp, "state_put", {"name": "migration", "value": "step 3 of 7"})
    assert first["saved"]
    got = call(mcp, "state_get", {"name": "migration"})
    assert got["value"] == "step 3 of 7" and got["version"] == first["version"]
    assert call(mcp, "state_put", {"name": "migration", "value": "step 4 of 7", "expected_version": got["version"]})["saved"]
    stale = call(mcp, "state_put", {"name": "migration", "value": "step 9", "expected_version": got["version"]})
    assert not stale["saved"] and stale["current"]["value"] == "step 4 of 7", stale

    memory.close()

    # read-only: only the reading tools exist
    ro = Memory(path, embed, embed, model="stand-in")
    names = {t.name for t in asyncio.run(server(ro, read_only=True).list_tools())}
    assert names == {"recall", "facts", "context", "detail", "related", "state_get", "brief", "brief_sources", "status"}, names
    ro.close()

    # a store made with one model is refused under another
    st = Memory(path, embed, embed, model="stand-in")
    s = st.status()
    assert s["owner"] and s["damaged"] == 0 and s["model"] == "stand-in" and s["memories"] >= 5, s
    st.close()
    try:
        Memory(path, lambda t: [0.0] * 32, lambda t: [0.0] * 32, model="other")
        raise AssertionError("opened with the wrong model")
    except ValueError as e:
        assert "stand-in" in str(e)
    print("ok")


if __name__ == "__main__":
    main()
