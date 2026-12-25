"""Keys that add, not replace: does a keyer merge facts that each add an item? LongMemEval-S's evidence
user turns, written in date order through `varvo.Memory` with a keyer (KEY_PROMPT and resolve_key, the
key model VARVO_KEY_LLM), each question in a fresh store. Two kinds of question:
- "How many ..." multi-session questions: each turn adds an item (a plant, a trip), so every turn
  should stay its own memory; a merge loses an item;
- knowledge updates: a later turn changes a value, so a merge is the point.
Reported: turns written, memories left, questions with a merge, and how many merges the one-change
shortcut (no model call) made.
    VARVO_KEY_LLM=mlx:mlx-community/Qwen3.5-9B-4bit python3 bench/run.py keys_add
"""
import os
import tempfile

import answer
from varvo import facts as vf

KEY_LLM = os.environ.get("VARVO_KEY_LLM") or answer.LLM


def evidence(x):
    return [t["content"] for s in x["haystack_sessions"] for t in s if t.get("has_answer") and t["role"] == "user"]


def kinds():
    ds = [x for x in answer.dataset() if "_abs" not in x["question_id"]]
    return {
        "adds (how many, multi-session)": [x for x in ds if x["question_type"] == "multi-session" and x["question"].lower().startswith("how many") and len(evidence(x)) >= 2],
        "updates (knowledge update)": [x for x in ds if x["question_type"] == "knowledge-update" and len(evidence(x)) >= 2],
    }


def merges(texts, keyer, embed):
    """Writes the texts through a keyed Memory; returns (memories left, merges by the shortcut)."""
    import varvo

    shortcut = [0]
    one = vf._one_change

    def counted(a, b):
        r = one(a, b)
        shortcut[0] += r
        return r

    vf._one_change = counted
    try:
        m = varvo.Memory(tempfile.mkdtemp() + "/s", embed, embed, model="bench", keyer=keyer)
        ids = {m.remember(t) for t in texts}
        m.close()
    finally:
        vf._one_change = one
    return len(ids), shortcut[0]


def keys_add():
    from retrieval import embed as emb

    keyer = lambda p: answer.ask(p, 64 if p.startswith("Fact:") else 4, KEY_LLM)[0]
    embed = lambda t: emb([t])[0].tolist()
    out = {"key_llm": KEY_LLM}
    for name, qs in kinds().items():
        written = left = merged_q = by_shortcut = 0
        for x in qs:
            ts = evidence(x)
            n, s = merges(ts, keyer, embed)
            written, left, by_shortcut = written + len(ts), left + n, by_shortcut + s
            merged_q += n < len(ts)
        out[name] = {"questions": len(qs), "turns": written, "memories_left": left, "questions_with_a_merge": merged_q, "merges_by_one_change_shortcut": by_shortcut}
        print(name, out[name], flush=True)
    return out


if __name__ == "__main__":  # a self-check with a stand-in keyer: every fact gets one key, the model never confirms
    h = lambda t: [float(len(t) % 7 + 1), 1.0, 0.0, 0.5]
    keyer = lambda p: "user | pet" if p.startswith("Fact:") else "no"
    assert merges(["I adopted a cat named Luna", "I adopted a dog named Rex today"], keyer, h)[0] == 2, "the model said no: two memories"
    assert merges(["I adopted a cat named Luna today", "I adopted a dog named Luna today"], keyer, h) == (1, 1), "one part changed: merged without a call"
    print("ok")
