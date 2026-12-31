"""The Python binding's lookups and rewrite: run with bench/.venv/bin/python bench/tests/test_binding.py"""
import tempfile
import varvo


def main():
    first = tempfile.mkdtemp() + "/s"
    varvo.Store.create(first, "m", 4).close()
    varvo.Store.set_setting(first, "helper_model.min_tokens", "0")  # a Python helper counts as a model
    s = varvo.Store.open(first)
    home = s.write("Maya lives in Lisbon near the river", [0.0, 1.0, 0.0, 0.0], keep=["Lisbon"])
    s.flush()
    assert s.current(home) == ("Maya lives in Lisbon near the river", 0, 3)
    # a less trusted source that contradicts is only noted; the user's own update rewrites
    assert s.rewrite_on_surprise(home, "Maya lives in Madrid", [0.6, 0.8, 0.0, 0.0], lambda m, n: "contradicts", trust=0, source_kind=3, provenance='{"url":"directory"}') == "conflict_noted"
    assert s.current(home)[0] == "Maya lives in Lisbon near the river"
    assert s.rewrite_on_surprise(home, "Maya moved from Lisbon to Porto", [0.8, 0.6, 0.0, 0.0], lambda m, n: "contradicts") == "rewritten"
    assert s.current(home)[0] == "Maya moved from Lisbon to Porto"
    # a judge that fails is treated as "adds": nothing is overwritten
    assert s.rewrite_on_surprise(home, "Something else", [0.0, 0.0, 1.0, 0.0], lambda m, n: 1 / 0) == "noted"
    assert s.current(home)[0] == "Maya moved from Lisbon to Porto"
    s.advance_agent_clock(60 * 3600)  # weak now: it fades, through the Python helper
    asked = []
    s.sleep(gist=lambda text, level, keep: asked.append(level) or "Maya now lives in Porto")
    text, level, _ = s.current(home)
    assert level > 0 and asked and text == "Maya now lives in Porto", (level, asked, text)
    hit = s.recall("where does Maya live", [0.8, 0.6, 0.0, 0.0], k=1)[0]
    assert hit[0] == home and hit[5] == level, hit  # recall says the text is shortened
    assert s.recall_detail(home) == ("Maya moved from Lisbon to Porto", 0, 3), "the full version, from the archive"
    s.close()

    # sessions, classes, the tool cache and focus, as the Rust API has them
    path = tempfile.mkdtemp() + "/p"
    s = varvo.Store.create(path, "m", 4)
    turns = [s.write(t, [0.0, 0.0, 1.0, 0.1 * i], session_no=7) for i, t in enumerate(["user asks for a flight to Oslo", "agent searches", "agent books SK 4123"])]
    s.write("weather Paris: sunny, 21 C", [1.0, 0.0, 0.0, 0.0], trust=1, source_kind=2, provenance='{"tool":"weather"}', memory_class="cache", cache_key=("weather", '{"city":"Paris"}'))
    rule = s.write("Always answer in English", [0.0, 0.0, 0.0, 1.0], memory_class="pinned")
    s.flush()
    assert [r[0] for r in s.replay(7)] == turns and s.replay(7)[2][1] == "agent books SK 4123"
    assert s.cache_get("weather", '{"city":"Paris"}')[1] == "weather Paris: sunny, 21 C"
    assert s.cache_get("weather", '{"city":"Rome"}') is None
    s.write("task state: step 4 of 7", [0.0, 1.0, 0.0, 0.0], trust=2, source_kind=1, provenance='{"origin":"agent"}', memory_class="pinned")  # the agent's own state
    try:
        s.write("tool result", [0.0, 1.0, 0.0, 0.0], trust=1, source_kind=2, provenance='{"tool":"x"}', memory_class="pinned")
        raise AssertionError("a tool pinned its output")
    except RuntimeError as e:
        assert "trust 2 or higher" in str(e)
    hit = s.recall("flight", [0.0, 0.0, 1.0, 0.0], k=1)[0][0]
    assert hit in s.focus(), "recall adds to focus"
    s.focus_pin(rule)
    s.focus_remove(hit)
    assert rule in s.focus() and hit not in s.focus()
    # search: filters, a reranker, and citations
    s.write("a forum says the flight is cancelled", [0.0, 0.0, 1.0, 0.0], trust=0, source_kind=3, provenance='{"url":"https://forum.example"}')
    s.flush()
    web = s.search("flight", [0.0, 0.0, 1.0, 0.0], k=3, sources=["web"])
    assert len(web) == 1 and web[0]["source"] == "web" and web[0]["provenance"] == '{"url":"https://forum.example"}', web
    assert all(h["trust"] == 3 for h in s.search("flight", [0.0, 0.0, 1.0, 0.0], k=5, min_trust=3))
    order = s.search("flight", [0.0, 0.0, 1.0, 0.0], k=2, rerank=lambda cue, texts: [len(t) for t in texts], rerank_depth=10)
    assert len(order) == 2 and len(order[0]["text"]) >= len(order[1]["text"]), order
    try:
        s.search("flight", [0.0, 0.0, 1.0, 0.0], rerank=lambda cue, texts: 1 / 0)
        raise AssertionError("a failing reranker was ignored")
    except ZeroDivisionError:
        pass
    # the answer cache: reused only while its sources are unchanged
    src = [h["id"] for h in s.search("flight", [0.0, 0.0, 1.0, 0.0], k=2)]
    s.answer_put("Is my flight on?", "m1", "Yes, it leaves at 9.", [0.0, 0.0, 1.0, 0.0], src)
    assert s.answer_get("is my  flight on?", "m1") == "Yes, it leaves at 9."
    assert s.answer_get("Is my flight on?", "m1", recalled=src[:1]) is None
    s.delete(src[0])
    assert s.answer_get("Is my flight on?", "m1") is None
    # the meter: what recall returned, the cache's hits and misses, and the caller's tokenizer
    m = s.meter()
    assert m["recalls"] >= 1 and m["answer_cache_hits"] == 1 and m["answer_cache_misses"] == 2 and m["recall_cost"] is None, m
    s.set_tokenizer(lambda t: 1000)
    before = s.meter()["tokens_returned"]
    n = len(s.recall("flight", [0.0, 0.0, 1.0, 0.0], k=1))
    assert s.meter()["tokens_returned"] == before + 1000 * n and "caller" in s.meter()["tokenizers"]
    s.close()
    # the tool cache: opt the tool in, then a hit, a changed file, a tag, and cached()
    varvo.Store.set_setting(path, "cache.tools.search", '{"version": "1", "ttl_seconds": 3600}')
    s = varvo.Store.open(path)
    try:
        s.tool_put("send_email", "{}", "sent", [1.0, 0.0, 0.0, 0.0])
        raise AssertionError("a tool not listed was cached")
    except RuntimeError as e:
        assert "cache.tools" in str(e)
    src = path + "/../tool-input.txt"
    open(src, "w").write("v1")
    s.tool_put("search", '{"q": "a", "n": 1}', "found a", [1.0, 0.0, 0.0, 0.0], depends_on=[src], tags=["docs"])
    assert s.tool_get("search", '{"n":1,"q":"a"}')["text"] == "found a"
    open(src, "w").write("version 2")
    assert s.tool_get("search", '{"n":1,"q":"a"}') is None
    s.tool_put("search", '{"q": "b"}', None, [1.0, 0.0, 0.0, 0.0], tags=["docs"])
    assert s.tool_get("search", '{"q": "b"}') == {"text": None, "id": s.tool_get("search", '{"q": "b"}')["id"]}
    assert s.tool_invalidate("docs") >= 1 and s.tool_get("search", '{"q": "b"}') is None
    runs = []
    for _ in range(2):
        assert varvo.cached(s, "search", '{"q": "c"}', lambda: runs.append(1) or "ran", [1.0, 0.0, 0.0, 0.0]) == "ran"
    assert len(runs) == 1
    snap = tempfile.mkdtemp() + "/snap"
    r = s.snapshot(snap)
    assert r["files"] >= 3 and r["copied"] == r["files"], r
    assert s.snapshot(snap)["copied"] < r["copied"], "the second copies only what changed"
    s.close()
    t = varvo.Store.open(snap)
    assert t.stats()["memories"] >= 1, "the snapshot opens as a store"
    t.close()
    print("ok")


if __name__ == "__main__":
    main()
# the same rotation seed, the same recall from two stores built alike
import tempfile as _t, random as _r
_rng = _r.Random(7)
_vecs = [[_rng.gauss(0, 1) for _ in range(16)] for _ in range(300)]
_hits = []
for _ in range(2):
    _s = varvo.Store.create(_t.mkdtemp() + "/s", "m", 16, rotation_seed=42)
    _s.write_many([f"memory {i}" for i in range(300)], _vecs)
    _hits.append([h[1] for h in _s.recall("memory", _vecs[3], k=20)])
    _s.close()
assert _hits[0] == _hits[1], _hits
print("ok: rotation seed")
# a memory standing for a file, recalled by its kind
_s = varvo.Store.create(_t.mkdtemp() + "/s", "m", 16, rotation_seed=1)
_s.write_many([f"note {i}" for i in range(50)], _vecs[:50])
_media = '{"type":"image/jpeg","uri":"photos/1.jpg"}'
_id = _s.write("a photo of the beach", _vecs[60], media=_media)
_s.flush()
_h = _s.search("beach", _vecs[1], k=3, kinds=["image"])
assert [x["id"] for x in _h] == [_id] and _h[0]["media"] == _media, _h
assert all(x["media"] is None for x in _s.search("beach", _vecs[1], k=3, kinds=["text"]))
try:
    _s.write("x", _vecs[2], media='{"type":"jpeg"}')
    raise AssertionError("bad media accepted")
except RuntimeError as e:
    assert "media is JSON" in str(e)
_s.close()
print("ok: media")
# the GIL is let go during I/O, so other threads run; a callback may call back into the store
import threading as _th
import time as _time
_s = varvo.Store.create(_t.mkdtemp() + "/s", "m", 16)
_ticks, _stop = [0], _th.Event()
def _spin():
    while not _stop.is_set():
        _ticks[0] += 1
        _time.sleep(0.001)
_spinner = _th.Thread(target=_spin)
_spinner.start()
_t0 = _time.time()
for _i in range(30):
    _s.write(f"fact {_i}", _vecs[_i])
    _s.flush()
_took = _time.time() - _t0
_stop.set()
_spinner.join()
assert _ticks[0] > _took * 1000 / 4, (_ticks, _took)  # with the GIL held through each fsync, it barely ran
_writers = [_th.Thread(target=lambda j=j: [_s.write(f"thread {j} fact {i}", _vecs[(j * 7 + i) % 60]) for i in range(20)]) for j in range(4)]
[w.start() for w in _writers]
[w.join() for w in _writers]
_s.flush()
_h = _s.search("fact", _vecs[0], k=5, rerank=lambda cue, texts: [len(_s.recall(t, _vecs[0], k=1)) for t in texts])
assert len(_h) == 5, _h
_s.close()
try:
    _s.recall("x", _vecs[0])
    raise AssertionError("a closed store answered")
except RuntimeError as e:
    assert "closed" in str(e)
print("ok: threads")


def _arrays():
    """write_many takes a 2-D array as well as lists: the same memories, any float dtype."""
    import numpy as np
    s = varvo.Store.create(tempfile.mkdtemp() + "/s", "m", 4)
    E = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]], dtype=np.float64)
    ids = s.write_many(["one", "two", "three"], E)
    assert len(ids) == 3
    h = s.search("two", [0, 1, 0, 0], 1)[0]
    assert h["text"] == "two" and abs(h["similarity"] - 1) < 1e-3, h
    assert s.write_many([], np.zeros((0, 4), np.float32)) == []
    try:
        s.write_many(["a", "b"], E)
        raise AssertionError("a row count unlike the texts' must raise")
    except RuntimeError:
        pass
    s.close()


_arrays()
print("ok: arrays")


def _columns():
    """columns() and to_arrow(): one row per live memory, embeddings as the caller gave them."""
    s = varvo.Store.create(tempfile.mkdtemp() + "/s", "m", 4)
    E = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]]
    ids = s.write_many(["one", "two", "three"], E)
    s.delete(ids[1])
    c = s.columns()
    assert c["dims"] == 4 and sorted(c["text"]) == ["one", "three"], c["text"]
    assert len(c["embedding"]) == 2 * 4 * 4 and len(c["id"]) == len(c["source"]) == 2
    import pyarrow as pa
    t = varvo.to_arrow(s)
    assert t.num_rows == 2 and t.schema.field("embedding").type == pa.list_(pa.float32(), 4)
    row = t.to_pylist()[[r["text"] for r in t.to_pylist()].index("three")]
    assert max(abs(a - b) for a, b in zip(row["embedding"], E[2])) < 0.02, row["embedding"]
    assert "embedding" not in varvo.to_arrow(s, embeddings=False).schema.names
    s.close()


_columns()
print("ok: columns")


def _changes():
    """changes(): each change once, a saved cursor carries on, from_now skips what is there."""
    root = tempfile.mkdtemp() + "/s"
    s = varvo.Store.create(root, "m", 4)
    a = s.write("the deploy is on Friday", [1, 0, 0, 0])
    s.flush()
    got, cur = s.changes()
    assert [c["kind"] for c in got] == ["written"] and got[0]["id"] == a and got[0]["text"] is None, got
    _, now = s.changes(from_now=True)
    assert s.changes(cur)[0] == [] and s.changes(now)[0] == []
    s.rewrite_on_surprise(a, "the deploy moved to Monday", [1, 1, 0, 0], lambda old, new: "contradicts")
    s.rewrite_on_surprise(a, "a web page says Sunday", [1, 0, 0, 0], lambda old, new: "contradicts", trust=0, source_kind=3)
    gone = s.write("scratch", [0, 0, 1, 0])
    s.flush()
    s.delete(gone)
    s.flush()
    got, cur = s.changes(cur, True)
    assert [c["kind"] for c in got] == ["replaced", "conflict", "written", "deleted"], got
    assert got[0]["text"] == "the deploy moved to Monday" and got[1]["source"] == "web"
    assert s.changes(cur)[0] == []
    try:
        s.changes(b"junk")
        raise AssertionError("a damaged cursor was accepted")
    except RuntimeError:
        pass
    s.close()


_changes()
print("ok: changes")
