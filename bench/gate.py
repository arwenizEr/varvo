"""Rerank and gate on LongMemEval-S: does a cross-encoder put the evidence higher than meaning alone,
and does its best score tell a question the history can answer from one it can't (the 30 abstention
questions, whose answer was never said)? For each question, its history's rounds nearest by meaning
(the top n) are scored by the cross-encoder. No answering model runs.

Reported, for meaning and for the reranker: evidence in the top 5 and the top 10 rounds (an answer
session among them, over the answerable questions); the gate's AUC (how often an answerable question's
best score beats an abstention question's); and, at the floor that keeps 95% of answerable questions,
the share of abstention questions it stops.

    python3 bench/run.py gate BAAI/bge-reranker-v2-m3 50
"""
import time

import numpy as np

import answer
from retrieval import QUERY_PREFIX, embed


def auc(yes, no):
    yes, no = np.asarray(yes), np.asarray(no)
    return float(((yes[:, None] > no[None, :]).mean() + 0.5 * (yes[:, None] == no[None, :]).mean()))


def floor_stops(yes, no, keep=0.95):
    t = np.quantile(np.asarray(yes), 1 - keep)
    return float(np.mean(np.asarray(no) < t))


def gate(model="BAAI/bge-reranker-v2-m3", n="50"):
    from sentence_transformers import CrossEncoder

    n, ce = int(n), CrossEncoder(model, device="mps", max_length=512)
    rows, t0 = [], time.time()
    for done, x in enumerate(answer.dataset()):
        answer.guard()  # the STOP file and the memory floor, as for a model's answers
        if done % 50 == 0:
            print(f"  {done} questions, {time.time() - t0:.0f} s", flush=True)
        rs = answer.rounds(x)
        c = answer.embeddings([t for _, t in rs]) @ embed([x["question"]], QUERY_PREFIX)[0]
        top = np.argsort(-c)[:n]
        s = np.asarray(ce.predict([(x["question"], rs[i][1]) for i in top], batch_size=16, show_progress_bar=False))
        want = set(x["answer_session_ids"])
        rows.append({
            "abs": x["question_id"].endswith("_abs"),
            "meaning": float(c[top[0]]), "rerank": float(s.max()),
            "hit": {f"{how}@{k}": bool(want & {rs[i][0] for i in order[:k]}) for how, order in (("meaning", top), ("rerank", top[np.argsort(-s)])) for k in (5, 10)},
        })
    answer.save_embeddings()
    ok = [r for r in rows if not r["abs"]]
    no = [r for r in rows if r["abs"]]
    out = {"model": model, "candidates": n, "questions": len(rows), "abstention": len(no), "seconds_per_question": round((time.time() - t0) / len(rows), 3)}
    for key in ok[0]["hit"]:
        out[f"evidence_{key}"] = round(sum(r["hit"][key] for r in ok) / len(ok), 4)
    for how in ("meaning", "rerank"):
        yes, nos = [r[how] for r in ok], [r[how] for r in no]
        out[f"gate_auc_{how}"] = round(auc(yes, nos), 4)
        out[f"gate_stops_at_95_{how}"] = round(floor_stops(yes, nos), 4)
    return out
