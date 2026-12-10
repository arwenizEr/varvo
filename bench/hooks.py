"""What the skill's `offload` would save on real agent sessions: Claude Code transcripts on this
machine (~/.claude/projects/*/*.jsonl, read here, never copied; only counts are reported). A tool
result over `lines` lines is replaced by its last `tail` lines, as `memory.py offload` prints them,
the whole output kept in the store. Saved text is counted once (the transcript's size) and as the
prompt reads it again: a result stays in the context for every later model call of its session, so
each character saved is counted once per later assistant message (no compaction assumed, an upper
bound). Characters, not tokens: the meter's chars/4 would scale both sides alike.

    python3 bench/run.py hooks 100 40
"""
import glob
import json
import os


def _results(path):
    """Per session: each tool result's text and the number of assistant messages after it."""
    out, calls = [], 0
    for line in open(path, encoding="utf-8"):
        try:
            m = json.loads(line).get("message") or {}
        except (ValueError, AttributeError):
            continue
        if m.get("role") == "assistant":
            calls += 1
        c = m.get("content")
        for b in c if isinstance(c, list) else []:
            if isinstance(b, dict) and b.get("type") == "tool_result":
                x = b.get("content")
                out.append((x if isinstance(x, str) else "\n".join(y.get("text", "") for y in x or [] if isinstance(y, dict)), calls))
    return [(text, calls - at) for text, at in out], os.path.getsize(path)


def hooks(lines="100", tail="40"):
    lines, tail = int(lines), int(tail)
    sessions = [_results(p) for p in glob.glob(os.path.expanduser("~/.claude/projects/*/*.jsonl"))]
    rs = [r for s, _ in sessions for r in s]
    long = [(t, after) for t, after in rs if t.count("\n") + 1 > lines]
    cut = lambda t: len(t) - len("\n".join(t.splitlines()[-tail:]))
    sizes = sorted(t.count("\n") + 1 for t, _ in rs)
    return {
        "sessions": len(sessions), "tool_results": len(rs), "lines": lines, "tail": tail,
        "result_lines_median": sizes[len(sizes) // 2], "result_lines_p90": sizes[int(len(sizes) * 0.9)],
        "offloaded": len(long),
        "tool_result_chars": sum(len(t) for t, _ in rs),
        "saved_chars": sum(cut(t) for t, _ in long),
        "saved_share_of_tool_results": round(sum(cut(t) for t, _ in long) / max(1, sum(len(t) for t, _ in rs)), 4),
        # as the prompt reads them: each result once per later model call
        "saved_share_read_again": round(sum(cut(t) * after for t, after in long) / max(1, sum(len(t) * after for t, after in rs)), 4),
    }
