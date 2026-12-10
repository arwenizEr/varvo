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


ASK = (
    "Below is part of a tool's output from a coding session. Write one question an engineer might "
    "later ask whose answer is a specific detail found only in this part (a number, a name, a path, "
    "an error message), and the answer. Reply in exactly two lines:\nQ: <question>\nA: <answer>\n\n"
    "Output part:\n{part}"
)
READ = (
    "You are an agent in a coding session. Below is what you have of an earlier tool's output.\n\n"
    "{ctx}\n\nQuestion: {q}\nAnswer briefly from the output above. If it does not contain the "
    "answer, say you don't know."
)


def cut_details(n="100", lines="100", tail="40", k="5", rerank="", read="yes"):
    """Does a cut output cost the agent a detail? Long results from the same transcripts as `hooks`
    are offloaded into one store (as `memory.py offload` does); for a sample, the local model writes a
    question whose answer is in the cut part, and the reader answers from the kept tail alone, then
    from the tail plus Varvo's top k parts for the question; the model judges both. Counts only: no
    question, answer or output text is written anywhere but the model cache under bench/data.
    `rerank` names a fastembed cross-encoder for recall; `read=no` skips the reader and reports how
    often the source output is among the top 5, 10 and 20 parts."""
    import random
    import tempfile

    import answer
    import varvo

    lines, tail, k = int(lines), int(tail), int(k)
    rs = [t for p in sorted(glob.glob(os.path.expanduser("~/.claude/projects/*/*.jsonl"))) for t, _ in _results(p)[0]]
    long = [t for t in rs if t.count("\n") + 1 > lines]
    check = answer.judge_prompt()
    with tempfile.TemporaryDirectory() as d:
        m = varvo.Memory.open(d, rerank=varvo.mcp_server.fastembed_reranker(rerank) if rerank else None)
        owner = {}
        for i, t in enumerate(long):
            for id_ in m.remember_document(t, source="tool", origin="offload"):
                owner[id_] = i
        picked = random.Random(0).sample(range(len(long)), min(int(n), len(long)))
        right, found, asked, within = {"tail": 0, "recall": 0}, 0, 0, {5: 0, 10: 0, 20: 0}
        for i in picked:
            ls = long[i].splitlines()
            cut = "\n".join(ls[:-tail])
            mid = len(cut) // 2
            part = cut[max(0, mid - 1500): mid + 1500]  # from the middle of what was cut
            qa = answer.ask(ASK.format(part=part), 120)[0]
            q = next((l[2:].strip() for l in qa.splitlines() if l.startswith("Q:")), "")
            a = next((l[2:].strip() for l in qa.splitlines() if l.startswith("A:")), "")
            if not q or not a:
                continue
            asked += 1
            if read == "no":
                for j in within:
                    within[j] += any(owner.get(h["id"]) == i for h in m.recall(q, k=j))
                continue
            kept = "\n".join(ls[-tail:])[-6000:]
            hits = m.recall(q, k=k)
            found += any(owner.get(h["id"]) == i for h in hits)
            recalled = "\n\n".join(h["text"] for h in hits)[:6000]
            for name, ctx in (("tail", f"Last {tail} lines:\n{kept}"), ("recall", f"Last {tail} lines:\n{kept}\n\nRecalled from memory:\n{recalled}")):
                reply = answer.ask(READ.format(ctx=ctx, q=q), 200)[0]
                right[name] += "yes" in answer.ask(check("single-session-user", q, a, reply), 10)[0].lower()
        m.close()
    if read == "no":
        return {"offloaded_results": len(long), "questions": asked, "rerank": rerank or None, "source_in_top": {j: round(v / max(1, asked), 4) for j, v in within.items()}}
    return {"offloaded_results": len(long), "questions": asked, "lines": lines, "tail": tail, "k": k,
            "llm": answer.LLM, "right_from_tail": round(right["tail"] / max(1, asked), 4),
            "right_with_recall": round(right["recall"] / max(1, asked), 4),
            "source_in_recall": round(found / max(1, asked), 4)}


ASK_NAMED = (
    "Below is part of the output of a tool call in a coding session, and the call. Write one question "
    "an engineer might later ask about a specific detail found only in this part (a number, a name, a "
    "path, an error message), naming the call it came from as an engineer would (\"in the output of "
    "...\"), and the answer. Reply in exactly two lines:\nQ: <question>\nA: <answer>\n\n"
    "Call: {call}\n\nOutput part:\n{part}"
)


def _calls(path):
    """Per session: (tool call as text, its result's text), the call a Bash command or the tool's name and input."""
    calls, out = {}, []
    for line in open(path, encoding="utf-8"):
        try:
            m = json.loads(line).get("message") or {}
        except (ValueError, AttributeError):
            continue
        for b in m.get("content") if isinstance(m.get("content"), list) else []:
            if not isinstance(b, dict):
                continue
            if b.get("type") == "tool_use":
                i = b.get("input") or {}
                calls[b.get("id")] = f"$ {i['command']}" if "command" in i else f"{b.get('name')} {json.dumps(i)[:300]}"
            elif b.get("type") == "tool_result":
                x = b.get("content")
                out.append((calls.get(b.get("tool_use_id"), ""), x if isinstance(x, str) else "\n".join(y.get("text", "") for y in x or [] if isinstance(y, dict))))
    return out


def cut_named(n="100", lines="100", tail="40"):
    """Questions that name the call an output came from: how often recall finds that output among
    the long ones offloaded, with each part stored plain or starting with its call
    (`remember_document(title=...)`). No reader; counts only."""
    import random
    import tempfile

    import answer
    import varvo

    lines, tail = int(lines), int(tail)
    long = [(c, t) for p in sorted(glob.glob(os.path.expanduser("~/.claude/projects/*/*.jsonl"))) for c, t in _calls(p) if t.count("\n") + 1 > lines]
    qs = []
    for i in random.Random(0).sample(range(len(long)), min(int(n), len(long))):
        cut = "\n".join(long[i][1].splitlines()[:-tail])
        mid = len(cut) // 2
        qa = answer.ask(ASK_NAMED.format(call=long[i][0], part=cut[max(0, mid - 1500): mid + 1500]), 160)[0]
        q = next((l[2:].strip() for l in qa.splitlines() if l.startswith("Q:")), "")
        if q:
            qs.append((i, q))
    out = {"offloaded_results": len(long), "questions": len(qs)}
    for name, titled in (("plain", False), ("titled", True)):
        with tempfile.TemporaryDirectory() as d:
            m = varvo.Memory.open(d)
            owner = {id_: i for i, (c, t) in enumerate(long) for id_ in m.remember_document(t, source="tool", origin="offload", title=c if titled else None)}
            out[name] = {k: round(sum(any(owner.get(h["id"]) == i for h in m.recall(q, k=k)) for i, q in qs) / max(1, len(qs)), 4) for k in (5, 10, 20)}
            m.close()
        print(name, out[name], flush=True)
    return out
