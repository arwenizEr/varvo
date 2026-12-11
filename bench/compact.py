"""What a compaction keeps: an agent harness, its context full, replaces the old turns with a summary
the model writes. Here each LoCoMo conversation is compacted the way a harness does it as the
conversation goes on: after each session the model rewrites its running summary with that session
in it. Then the same questions and reader as `tokens` (bench/answer.py's evaluate, judged by the
same local model), with four contexts: the summary alone, the summary plus Varvo's recall of the
turns the `precompact` hook kept, Varvo alone, and the whole history.

With `budget` (characters), compaction waits, as a harness's does, until the sessions not yet
summarized would pass the budget; the context then holds the summary and the sessions since the
last compaction, word for word.

    python3 bench/run.py compact 200 20          # after every session
    python3 bench/run.py compact 200 20 32000    # when the context fills
"""
import answer

SUMMARY_TOKENS = 700  # about 500 words: a harness's summary is short next to the history

PROMPT = (
    "You are compacting a long chat so it can go on in a smaller context. Below is your summary of "
    "the chat so far, then the next session. Write the updated summary: keep who said what, names, "
    "places, dates (as dates, not 'yesterday'), events, plans and preferences; drop small talk. "
    "At most 500 words. Output only the summary.\n\n"
    "Summary so far:\n{summary}\n\n"
    "Next session ({date}):\n{session}"
)


MANY = PROMPT.replace("then the next session.", "then the next sessions.").replace("Next session ({date})", "Next sessions ({date})")


def summary(x, budget=0):
    """The running summary after the conversation's last session, and the sessions since the last
    compaction (none with no budget); each step cached by `ask`."""
    s, pending = "(none yet)", []
    for date, sess in zip(x["haystack_dates"], x["haystack_sessions"]):
        text = "\n".join(f"{t['role']}: {t['content']}" for t in sess)
        if not budget:
            s = answer.ask(PROMPT.format(summary=s, date=date, session=text), SUMMARY_TOKENS)[0].strip()
            continue
        if pending and sum(len(p) for _, p in pending) + len(text) > budget:
            body = "\n\n".join(f"[{d}]\n{p}" for d, p in pending)
            s = answer.ask(MANY.format(summary=s, date=f"{pending[0][0]} to {pending[-1][0]}", session=body), SUMMARY_TOKENS)[0].strip()
            pending = []
        pending.append((date, text))
    return s, "\n\n".join(f"[{d}]\n{p}" for d, p in pending)


def compact(n="200", k="20", budget="0"):
    qs = answer.sample(answer.locomo_questions(), int(n))
    sums = {}
    for x in qs:
        conv = x["question_id"].split("-")[0]
        if conv not in sums:
            sums[conv] = summary(x, int(budget))
            print(f"  {conv}: summary {len(sums[conv][0])} chars, {len(sums[conv][1])} kept whole", flush=True)
    plain = answer.recall

    name = "summary" if not int(budget) else "compacted"

    def recall(system, x, k):
        s, recent = sums[x["question_id"].split("-")[0]]
        s = "Summary of the earlier chats:\n" + s + (f"\n\nThe latest chats, word for word:\n{recent}" if recent else "")
        if system == name:
            return s, set()
        if system == name + "+varvo":
            c, found = plain("varvo", x, k)
            return s + "\n\n" + c, found
        return plain(system, x, k)

    answer.recall = recall
    try:
        out = answer.evaluate("locomo", qs, f"{name},{name}+varvo,varvo,full", int(k))
    finally:
        answer.recall = plain
    out["budget"] = int(budget)
    out["summary_chars_mean"] = round(sum(len(s) for s, _ in sums.values()) / len(sums))
    out["kept_whole_chars_mean"] = round(sum(len(r) for _, r in sums.values()) / len(sums))
    out["systems"][name].pop("answer_sessions_recalled")
    return out
