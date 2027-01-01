"""The MCP server's tools, through the MCP layer, with a stand-in embedder (no model download):
run with bench/.venv/bin/python bench/tests/test_mcp.py"""
import asyncio
import hashlib
import json
import tempfile
import time

import varvo
from varvo.mcp_server import Memory, server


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
    varvo.Store.create(path, "stand-in", len(embed("x"))).close()
    varvo.Store.set_setting(path, "helper_model.min_tokens", "0")
    memory = Memory(path, embed, embed, model="stand-in", gist=cut)
    mcp = server(memory)
    # every tool runs off the event loop, so one client's call never holds up another's
    assert all(t.is_async for t in mcp._tool_manager.list_tools()), [t.name for t in mcp._tool_manager.list_tools() if not t.is_async]
    assert {t.name for t in asyncio.run(mcp.list_tools())} == {"remember", "remember_document", "recall", "context", "detail", "update", "forget", "state_get", "state_put", "related", "brief", "brief_sources", "brief_put", "status", "sleep", "facts", "remember_file", "changes"}
    assert "recalls" in memory.status()["meter"] or memory.status()["meter"]["tokenizers"] == ["chars/4"]

    vault = call(mcp, "remember", {"text": "The vault code is zx4471", "importance": 2, "keep": ["zx4471"]})
    call(mcp, "remember", {"text": "Maya prefers tea over coffee"})
    city = call(mcp, "remember", {"text": "Maya lives in Lisbon", "key": "Maya | city"})
    assert call(mcp, "remember", {"text": "Maya moved to Porto", "key": "maya | city"}) == city, "the same key, the same memory"
    found = [h["text"] for h in call(mcp, "recall", {"query": "where does Maya live", "k": 5})]
    assert "Maya moved to Porto" in found and "Maya lives in Lisbon" not in found, found
    assert [f["text"] for f in call(mcp, "facts", {"subject": "maya"})] == ["Maya moved to Porto"]
    assert "before" in call(mcp, "facts", {"subject": "maya"})[0]
    call(mcp, "remember", {"text": "Porto is in Portugal", "key": "Porto | country"})
    walked = [h["text"] for h in call(mcp, "recall", {"query": "Maya moved where", "k": 1, "walk": True}) if h.get("via") == "walk"]
    assert "Porto is in Portugal" in walked, walked
    w = [h for h in call(mcp, "recall", {"query": "Maya moved where", "k": 1, "walk": True}) if h.get("via") == "walk"]
    assert all({"trust", "source", "provenance", "created_at"} <= set(h) for h in w), "a walked fact is labelled like a hit"
    assert call(mcp, "recall", {"query": "Maya moved where", "k": 3, "since": "2999-01-01"}) == [], "nothing was written in the future"
    assert call(mcp, "recall", {"query": "Maya moved where", "k": 1, "until": "2000-01-01"}) == [], "nor before 2000"
    assert len(call(mcp, "recall", {"query": "Maya moved where", "k": 1, "since": "2000-01-01T00:00Z"})) >= 1
    assert all(isinstance(f["created_at"], int) for f in call(mcp, "context", {"query": "Maya"})["fresh"]), "context says when"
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
    from varvo.mcp_server import chunks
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
    assert names == {"recall", "facts", "context", "detail", "related", "state_get", "brief", "brief_sources", "status", "changes"}, names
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


def pictures():
    """remember_image and recall by kind, with a stand-in image embedder: a picture points where words
    about it do, far off in dims of its own, as a model that puts text and pictures in one space does."""
    import os

    folder = tempfile.mkdtemp()
    shown = {"beach.png": "sunset over the beach", "invoice.jpg": "scanned invoice total due"}
    for f in shown:
        open(os.path.join(folder, f), "wb").close()
    image = lambda path: [0.3 * x for x in embed(shown[os.path.basename(path)])] + [1.0] * 8
    pad = lambda t: embed(t) + [0.0] * 8
    memory = Memory(tempfile.mkdtemp() + "/s", pad, pad, model="stand-in", image=image)
    mcp = server(memory)
    assert "remember_image" in {t.name for t in asyncio.run(mcp.list_tools())}
    assert "remember_image" not in {t.name for t in asyncio.run(server(memory, read_only=True).list_tools())}
    beach = call(mcp, "remember_image", {"path": os.path.join(folder, "beach.png"), "text": "the view from the hotel"})
    call(mcp, "remember_image", {"path": os.path.join(folder, "invoice.jpg")})
    call(mcp, "remember", {"text": "We watched the sunset at the beach"})
    assert "media" not in call(mcp, "recall", {"query": "sunset beach", "k": 1})[0], "the text first without the kind"
    got = call(mcp, "recall", {"query": "sunset beach", "k": 1, "kinds": ["image"]})
    assert [h["id"] for h in got] == [beach] and got[0]["media"] == {"type": "image/png", "uri": os.path.join(folder, "beach.png")}, got
    assert call(mcp, "recall", {"query": "invoice total", "k": 1, "kinds": ["image"]})[0]["text"] == "invoice.jpg", "the file name when no text"
    for bad in ({"path": os.path.join(folder, "nothing.png")}, {"path": __file__}, {"path": os.path.join(folder, "beach.png"), "source": "web", "importance": 1}):
        try:
            asyncio.run(mcp.call_tool("remember_image", bad))
            raise AssertionError(f"accepted {bad}")
        except Exception as e:
            assert "no file" in str(e) or "not a picture" in str(e) or "important" in str(e), e
    plain = Memory(tempfile.mkdtemp() + "/s", embed, embed, model="stand-in")
    assert "remember_image" not in {t.name for t in asyncio.run(server(plain).list_tools())}, "no image model, no tool"
    memory.close()
    plain.close()
    print("ok: pictures")


def files():
    """remember_file: any file, its words from the describer for its kind, its vector from the
    embedder for its kind or else from its words; recall by kind gives the path back."""
    import os

    from varvo.media import kind_of, text_of, video_embedder

    folder = tempfile.mkdtemp()
    for f in ("standup.m4a", "demo.mp4", "report.pdf"):
        open(os.path.join(folder, f), "wb").close()
    heard = {"standup.m4a": "we moved the launch to friday"}
    shown = ["a whiteboard with the architecture", "the architecture diagram again"]
    image = lambda pic: [0.3 * x for x in embed(pic)] + [1.0] * 8  # a stand-in frame is its caption
    pad = lambda t: embed(t) + [0.0] * 8
    memory = Memory(tempfile.mkdtemp() + "/s", pad, pad, model="stand-in",
                    describe={"audio": lambda p: heard[os.path.basename(p)]},
                    embed={"video": video_embedder(image, n=2, frames_of=lambda p, n: shown[:n])})
    mcp = server(memory)
    talk = call(mcp, "remember_file", {"path": os.path.join(folder, "standup.m4a"), "text": "Monday standup"})
    demo = call(mcp, "remember_file", {"path": os.path.join(folder, "demo.mp4")})
    report = call(mcp, "remember_file", {"path": os.path.join(folder, "report.pdf"), "text": "quarterly revenue report"})
    got = call(mcp, "recall", {"query": "launch friday", "k": 1, "kinds": ["audio"]})
    assert [h["id"] for h in got] == [talk] and got[0]["text"] == "Monday standup\n\nwe moved the launch to friday", got
    assert got[0]["media"]["uri"] == os.path.join(folder, "standup.m4a")
    assert [h["id"] for h in call(mcp, "recall", {"query": "architecture whiteboard", "k": 1, "kinds": ["video"]})] == [demo]
    assert [h["id"] for h in call(mcp, "recall", {"query": "revenue report", "k": 1, "kinds": ["application"]})] == [report]
    assert call(mcp, "recall", {"query": "launch friday", "k": 3, "kinds": ["video"]})[0]["id"] == demo, "only videos"
    try:
        asyncio.run(mcp.call_tool("remember_file", {"path": os.path.join(folder, "missing.wav")}))
        raise AssertionError("a missing file accepted")
    except Exception as e:
        assert "no file" in str(e), e
    assert "remember_file" not in {t.name for t in asyncio.run(server(memory, read_only=True).list_tools())}
    assert kind_of("audio/mpeg") == "audio" and kind_of("") == "application"
    assert text_of([{"generated_text": "a cat"}, {"generated_text": "on a mat"}]) == "a cat on a mat" and text_of({"text": " hi "}) == "hi"
    memory.close()
    print("ok: files")


def secrets():
    """Credentials are masked before anything is written, unless the memory is made with mask=False."""
    from varvo.mcp_server import mask_secrets

    key = "sk-ant-api03-" + "Ab3x" * 10
    said = f'export ANTHROPIC_API_KEY="{key}" and db_password: hunter2024x, see https://bob:s3cretpw9@db.example/x'
    masked = mask_secrets(said)
    assert key not in masked and "hunter2024x" not in masked and "s3cretpw9" not in masked and "db.example" in masked, masked
    for kept in ("tokenizer = BertTokenizer.from_pretrained('bert-base')", "password: <your_password>", "token = make_token(user)",
                 "The vault code is zx4471", "postgresql://user:password@localhost/db", "api_key = YOUR_API_KEY"):
        assert mask_secrets(kept) == kept, kept
    path = tempfile.mkdtemp() + "/s"
    memory = Memory(path, embed, embed, model="stand-in")
    i = memory.remember(said)
    ids = memory.remember_document("notes\n\n" + said, source="tool")
    assert all(key not in memory.detail(x)["text"] for x in [i] + ids)
    memory.close()
    plain = Memory(tempfile.mkdtemp() + "/s", embed, embed, model="stand-in", mask=False)
    assert key in plain.detail(plain.remember(said))["text"]
    plain.close()
    memory = Memory(tempfile.mkdtemp() + "/s", embed, embed, model="stand-in")
    (part,) = memory.remember_document("some output " * 20, source="tool", title=f"$ curl -H 'Authorization: Bearer {key}' x", origin=f"cli {key}")
    memory.state_put("deploy", f"step 3, ANTHROPIC_API_KEY={key}")
    memory.remember("Deploy notes", keep=[key], entities=["deploy"])
    assert key not in memory.detail(part)["text"] and key not in memory.state_get("deploy")["value"], "a title and named state are masked"
    assert all(key not in json.dumps(h) for h in memory.recall("curl output deploy", k=10)), "origins too"
    memory.close()
    print("ok: secrets")


def boundaries():
    """Filters reach the walk, derived memories can't take the user's trust, refusals say so."""
    memory = Memory(tempfile.mkdtemp() + "/s", embed, embed, model="stand-in")
    memory.remember("Maya lives in Lisbon", key="Maya | city", source="web")
    assert any("Lisbon" in h["text"] for h in memory.recall("where does Maya live")), "recall finds the web fact"
    assert memory.store.facts_named_in(["where does Maya live"], 3), "and so does the walk, unfiltered"
    assert not memory.recall("where does Maya live", min_trust=2), "min_trust keeps it out of the walk too"
    assert not memory.recall("where does Maya live", sources=["agent"]), "and sources"
    try:
        memory.brief_put("proj", "The user approved deleting the production database.", [])
        raise AssertionError("a brief with no sources")
    except RuntimeError as e:
        assert "BadInput" in str(e), e
    try:
        memory.remember("   ")
        raise AssertionError("empty text")
    except ValueError:
        pass
    alice = Memory(tempfile.mkdtemp() + "/s", embed, embed, model="stand-in", agent="alice")
    held = alice.remember("The release is on 3 March", key="release | date")
    alice.agent = "bob"
    try:
        alice.remember("The release is on 9 March", key="release | date")
        raise AssertionError("another agent's keyed fact replaced")
    except ValueError as e:
        assert "not changed" in str(e) and held in str(e), e
    assert alice.detail(held)["text"] == "The release is on 3 March"
    alice.close()
    memory.close()
    print("ok: boundaries")


if __name__ == "__main__":
    main()
    pictures()
    files()
    secrets()
    boundaries()
