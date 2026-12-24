"""LongMemEval-S retrieval counted by session, as the benchmark's own retrieval protocol and most
memory systems report it (recall_any@k: an answer session among the first k distinct sessions;
recall_all@k: every answer session among them; found@k: the share of answer sessions among them).
Varvo stores one memory per round (a user turn and its reply), so its ranked rounds are read in order
and each new session counted once. Exact search over the same round embeddings is the baseline. No
model answers; the bge-small embeddings are those of the LongMemEval runs.

    python3 bench/run.py lme_sessions
"""
import numpy as np

import answer
from retrieval import QUERY_PREFIX, embed, fresh_store


def first_sessions(ranked_sessions, k):
    out = []
    for s in ranked_sessions:
        if s not in out:
            out.append(s)
            if len(out) == k:
                break
    return out


def scores(rows, ks=(5, 10)):
    out = {}
    for k in ks:
        got = [(set(first_sessions(r, k)), set(gold)) for r, gold in rows]
        out[f"recall_any@{k}"] = round(float(np.mean([bool(s & g) for s, g in got])), 4)
        out[f"recall_all@{k}"] = round(float(np.mean([g <= s for s, g in got])), 4)
        out[f"found@{k}"] = round(float(np.mean([len(s & g) / len(g) for s, g in got])), 4)
        out[f"rounds_any@{k}"] = round(float(np.mean([bool(set(r[:k]) & set(gold)) for r, gold in rows])), 4)
    return out


def lme_sessions(n="500", depth="100"):
    qs = answer.sample(answer.dataset(), int(n))
    rows = {"varvo": [], "exact": []}
    answerable = []
    for x in qs:
        rs = answer.rounds(x)
        e = answer.embeddings([t for _, t in rs])
        q = embed([x["question"]], QUERY_PREFIX)[0]
        rows["exact"].append([rs[i][0] for i in np.argsort(-(e @ q))[:int(depth)]])
        store = fresh_store(f"lme-{x['question_id']}")
        ids = store.write_many([t for _, t in rs], e.tolist())
        pos = {i: j for j, i in enumerate(ids)}
        rows["varvo"].append([rs[pos[h[0]]][0] for h in store.recall(x["question"], q.tolist(), k=int(depth))])
        store.close()
        answerable.append("_abs" not in x["question_id"])
    answer.save_embeddings()
    gold = [x["answer_session_ids"] for x in qs]
    out = {"questions": len(qs), "answerable": sum(answerable), "rounds_read": int(depth)}
    for system, ranked in rows.items():
        both = list(zip(ranked, gold))
        out[system] = {"answerable": scores([r for r, a in zip(both, answerable) if a]), "all": scores([r for r in both if r[1]])}
    return out


if __name__ == "__main__":  # a self-check of the counting, no data
    s = scores([(["a", "a", "b", "c"], ["b", "c"]), (["x", "y"], ["z"])], ks=(2,))
    assert s == {"recall_any@2": 0.5, "recall_all@2": 0.0, "found@2": 0.25, "rounds_any@2": 0.0}, s
    print("ok")
