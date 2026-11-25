"""The Python binding's lookups and rewrite: run with bench/.venv/bin/python bench/tests/test_binding.py"""
import tempfile
import silt_memory


def main():
    s = silt_memory.Store.create(tempfile.mkdtemp() + "/s", "m", 4)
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
    print("ok")


if __name__ == "__main__":
    main()
