"""Rerank and gate on LongMemEval-S: does a cross-encoder put the evidence higher than meaning alone,
and does its best score tell a question the history can answer from one it can't (the 30 abstention
questions, whose answer was never said)? For each question, its history's rounds nearest by meaning
(the top n) are scored by the cross-encoder. No answering model runs.

Reported, for meaning and for the reranker: evidence in the top 5 and the top 10 rounds (an answer
session among them, over the answerable questions); the gate's AUC (how often an answerable question's
best score beats an abstention question's); and, at the floor that keeps 95% of answerable questions,
the share of abstention questions it stops.

    python3 bench/run.py gate BAAI/bge-reranker-v2-m3 50

`gate_llm` asks the local model instead, against the reader's own "I don't know" (its docstring).
`rerank_answers` scores the reranker on answers (its docstring).
"""
import json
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


GATE = "Do the chats above hold what is needed to answer this question? Answer yes or no."


def gate_llm(n="120", k="20"):
    """The gate asked of the model itself, against the reader's own "I don't know": LongMemEval-S's 30
    abstention questions and n answerable ones spread over the types, Varvo's recalled rounds as the
    context. For each, the local model is asked whether the context holds what the question needs
    (GATE, a few tokens), then the reader answers as in answer.py, and LongMemEval's judge scores
    that answer. Gated, a no stands for "I don't know": right on an abstention question, wrong on
    the rest. The gate's prompt starts as the reader's, so the model reads the context once."""
    data = answer.dataset()
    no = [x for x in data if x["question_id"].endswith("_abs")]
    qs = no + answer.sample([x for x in data if not x["question_id"].endswith("_abs")], int(n))
    check, rows, t0 = answer.judge_prompt(), [], time.time()
    for i, x in enumerate(qs):
        ctx, _ = answer.recall("varvo", x, int(k))
        p = answer.reader_prompt(x, ctx)
        said = answer.ask(p.rsplit("\n\n", 1)[0] + "\n\n" + GATE, 4)[0]
        rows.append({"id": x["question_id"], "abs": x in no, "x": x, "gate": said.strip().lower().startswith("yes"),
                     "response": answer.ask(p, answer.LOCAL_MAX_TOKENS)[0]})
        if i % 25 == 24:
            print(f"  {i + 1}/{len(qs)}, {time.time() - t0:.0f} s", flush=True)
    answer.save_embeddings()
    for r in rows:
        x = r.pop("x")
        r["right"] = "yes" in answer.ask(check(x.get("judge_type", x["question_type"]), x["question"], x["answer"], r["response"], abstention=r["abs"]), answer.LOCAL_MAX_TOKENS)[0].lower()
    (answer.LME / f"details_gate_llm_{len(qs)}.json").write_text(json.dumps(rows, indent=1))
    ok, ab = [r for r in rows if not r["abs"]], [r for r in rows if r["abs"]]
    share = lambda xs, f: round(sum(map(f, xs)) / len(xs), 4)
    return {"llm": answer.LLM, "k": int(k), "answerable": len(ok), "abstention": len(ab), "seconds": round(time.time() - t0),
            "reader": {"answerable_right": share(ok, lambda r: r["right"]), "abstention_right": share(ab, lambda r: r["right"])},
            "gated": {"answerable_right": share(ok, lambda r: r["gate"] and r["right"]), "abstention_right": share(ab, lambda r: not r["gate"] or r["right"])},
            "gate_says_no": {"answerable": share(ok, lambda r: not r["gate"]), "answerable_reader_right": share(ok, lambda r: not r["gate"] and r["right"]), "abstention": share(ab, lambda r: not r["gate"])}}


def rerank_answers(model="BAAI/bge-reranker-v2-m3", n="120", k="20", depth="50"):
    """The reranker scored on answers: the same 150 questions as gate_llm, Varvo's recall as it is
    against the same recall with the cross-encoder reordering its top `depth` rounds (the library's
    `search(rerank=...)`) and keeping k. Each context fills answer.CONTEXT_CHARS in its order; the
    local reader answers and LongMemEval's judge scores, as in answer.py. Every context is made
    first and the cross-encoder let go before the reader loads."""
    from sentence_transformers import CrossEncoder

    data = answer.dataset()
    qs = [x for x in data if x["question_id"].endswith("_abs")] + answer.sample([x for x in data if not x["question_id"].endswith("_abs")], int(n))
    ce, k, ctx, t0 = CrossEncoder(model, device="mps", max_length=512), int(k), {}, time.time()
    score = lambda q, texts: [float(s) for s in ce.predict([(q, t) for t in texts], batch_size=16, show_progress_bar=False)]
    for x in qs:
        answer.guard()
        ctx[("varvo", x["question_id"])] = answer.recall("varvo", x, k)[0]
        texts = [t for _, t in answer.rounds(x)]
        store = answer.fresh_store(f"lme-rr-{x['question_id']}")
        store.write_many(texts, answer.embeddings(texts).tolist())
        hits = store.search(x["question"], embed([x["question"]], QUERY_PREFIX)[0].tolist(), k=k, rerank=score, rerank_depth=int(depth))
        store.close()
        ctx[("rerank", x["question_id"])] = answer.context([h["text"] for h in hits])
    answer.save_embeddings()
    rerank_s = round((time.time() - t0) / len(qs), 2)
    del ce
    import torch

    torch.mps.empty_cache()
    check, rows = answer.judge_prompt(), {}
    for system in ("varvo", "rerank"):
        for x in qs:
            said = answer.ask(answer.reader_prompt(x, ctx[(system, x["question_id"])]), answer.LOCAL_MAX_TOKENS)[0]
            ok = "yes" in answer.ask(check(x.get("judge_type", x["question_type"]), x["question"], x["answer"], said, abstention=x["question_id"].endswith("_abs")), answer.LOCAL_MAX_TOKENS)[0].lower()
            rows.setdefault(x["question_id"], {"type": "abstention" if x["question_id"].endswith("_abs") else x["question_type"]})[system] = ok
    (answer.LME / f"details_rerank_answers_{len(qs)}.json").write_text(json.dumps(rows, indent=1))
    out = {"reranker": model, "depth": int(depth), "k": k, "llm": answer.LLM, "questions": len(qs), "rerank_seconds_per_question": rerank_s,
           "better": sum(r["rerank"] and not r["varvo"] for r in rows.values()), "worse": sum(r["varvo"] and not r["rerank"] for r in rows.values())}
    for system in ("varvo", "rerank"):
        by = {}
        for r in rows.values():
            by.setdefault(r["type"], []).append(r[system])
        out[system] = {"accuracy": round(sum(r[system] for r in rows.values()) / len(rows), 4), "by_type": {t: round(sum(v) / len(v), 4) for t, v in sorted(by.items())}}
    return out
