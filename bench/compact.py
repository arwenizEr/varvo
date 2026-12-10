"""What a compaction keeps: an agent harness, its context full, replaces the old turns with a summary
the model writes. Here each LoCoMo conversation is compacted the way a harness does it as the
conversation goes on: after each session the model rewrites its running summary with that session
in it. Then the same questions and reader as `tokens` (bench/answer.py's evaluate, judged by the
same local model), with four contexts: the summary alone, the summary plus Varvo's recall of the
turns the `precompact` hook kept, Varvo alone, and the whole history.

    python3 bench/run.py compact 200 20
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


def summary(x):
    """The running summary after the conversation's last session; each step cached by `ask`."""
    s = "(none yet)"
    for date, sess in zip(x["haystack_dates"], x["haystack_sessions"]):
        text = "\n".join(f"{t['role']}: {t['content']}" for t in sess)
        s = answer.ask(PROMPT.format(summary=s, date=date, session=text), SUMMARY_TOKENS)[0].strip()
    return s


def compact(n="200", k="20"):
    qs = answer.sample(answer.locomo_questions(), int(n))
    sums = {}
    for x in qs:
        conv = x["question_id"].split("-")[0]
        if conv not in sums:
            sums[conv] = summary(x)
            print(f"  {conv}: summary {len(sums[conv])} chars", flush=True)
    plain = answer.recall

    def recall(system, x, k):
        s = "Summary of the earlier chats:\n" + sums[x["question_id"].split("-")[0]]
        if system == "summary":
            return s, set()
        if system == "summary+varvo":
            c, found = plain("varvo", x, k)
            return s + "\n\n" + c, found
        return plain(system, x, k)

    answer.recall = recall
    try:
        out = answer.evaluate("locomo", qs, "summary,summary+varvo,varvo,full", int(k))
    finally:
        answer.recall = plain
    out["summary_chars_mean"] = round(sum(map(len, sums.values())) / len(sums))
    out["systems"]["summary"].pop("answer_sessions_recalled")
    return out
