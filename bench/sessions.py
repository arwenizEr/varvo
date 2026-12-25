"""LongMemEval-S retrieval counted by session, as the benchmark's own retrieval protocol and most
memory systems report it (recall_any@k: an answer session among the first k distinct sessions;
recall_all@k: every answer session among them; found@k: the share of answer sessions among them).
Varvo stores one memory per round (a user turn and its reply), so its ranked rounds are read in order
and each new session counted once. Exact search over the same round embeddings is the baseline. No
model answers; the bge-small embeddings are those of the LongMemEval runs.

    python3 bench/run.py lme_sessions

`session_context` scores contexts built from those sessions on answers (its docstring).
"""
import time

import json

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


def ranked_rounds(x, k):
    """Varvo's top k rounds of a question's history, as indices into answer.rounds(x)."""
    rs = answer.rounds(x)
    e = answer.embeddings([t for _, t in rs])
    store = fresh_store(f"lme-sc-{x['question_id']}")
    ids = store.write_many([t for _, t in rs], e.tolist())
    pos = {i: j for j, i in enumerate(ids)}
    top = [pos[h[0]] for h in store.recall(x["question"], embed([x["question"]], QUERY_PREFIX)[0].tolist(), k=k)]
    store.close()
    return top


def by_session(rs, picked, dates):
    """The picked rounds grouped by session, sessions in date order, rounds in the order said."""
    groups = {}
    for i in sorted(picked):
        groups.setdefault(rs[i][0], []).append(rs[i][1])
    order = sorted(groups, key=lambda s: dates[s])
    return "\n\n".join(f"### Session [{dates[s]}]\n" + "\n".join(groups[s]) for s in order)


def windows(rs, top, budget, around=1):
    """Each recalled round with `around` rounds either side in its own session, best hit first,
    until the budget is full."""
    picked, n = set(), 0
    for i in top:
        new = [j for j in range(i - around, i + around + 1) if 0 <= j < len(rs) and rs[j][0] == rs[i][0] and j not in picked]
        size = sum(len(rs[j][1]) for j in new)
        if n + size > budget:
            break
        picked.update(new)
        n += size
    return picked


def sessions(rs, top, budget):
    """Whole sessions, in the order of their best recalled round, while they fit; the first is cut
    to its recalled rounds and their neighbours if it alone is over the budget."""
    picked, n, seen = set(), 0, []
    for i in top:
        if rs[i][0] not in seen:
            seen.append(rs[i][0])
    for s in seen:
        own = [j for j, r in enumerate(rs) if r[0] == s]
        size = sum(len(rs[j][1]) for j in own)
        if n + size > budget:
            if not picked:
                return windows(rs, [i for i in top if rs[i][0] == s], budget)
            break
        picked.update(own)
        n += size
    return picked


def release():
    """Lets go of the embedding model and the cached embeddings before the reader loads: guard()
    counts this process's memory too."""
    import gc

    import retrieval
    import torch

    retrieval._model, answer._emb = None, None
    gc.collect()
    torch.mps.empty_cache()


def session_context(n="120", k="20"):
    """Contexts by session, scored on answers: the same 150 LongMemEval-S questions as gate_llm (the
    30 abstention questions and n answerable ones spread over the types), each context within
    answer.CONTEXT_CHARS. "varvo": the k recalled rounds in rank order, as in answer.py; "window":
    each recalled round with the rounds before and after it in its session; "session": the whole
    sessions of the recalled rounds, best first, while they fit. Both group rounds under their
    session's date, sessions in date order. The local reader answers and LongMemEval's judge scores."""
    data = answer.dataset()
    qs = [x for x in data if x["question_id"].endswith("_abs")] + answer.sample([x for x in data if not x["question_id"].endswith("_abs")], int(n))
    ctx, used, t0 = {}, {}, time.time()
    for x in qs:
        rs = answer.rounds(x)
        dates = dict(zip(x["haystack_session_ids"], x["haystack_dates"]))
        top = ranked_rounds(x, 100)
        ctx[("varvo", x["question_id"])] = answer.recall("varvo", x, int(k))[0]
        for system, pick in (("window", windows), ("session", sessions)):
            picked = pick(rs, top, answer.CONTEXT_CHARS)
            ctx[(system, x["question_id"])] = by_session(rs, picked, dates)
            used.setdefault(system, []).append(len({rs[i][0] for i in picked} & set(x["answer_session_ids"])) / max(1, len(x["answer_session_ids"])))
    answer.save_embeddings()
    release()
    systems = ("varvo", "window", "session")
    check, rows = answer.judge_prompt(), {}
    for system in systems:
        for i, x in enumerate(qs):
            answer.guard()
            said = answer.ask(answer.reader_prompt(x, ctx[(system, x["question_id"])]), answer.LOCAL_MAX_TOKENS)[0]
            ok = "yes" in answer.ask(check(x.get("judge_type", x["question_type"]), x["question"], x["answer"], said, abstention=x["question_id"].endswith("_abs")), answer.LOCAL_MAX_TOKENS)[0].lower()
            rows.setdefault(x["question_id"], {"type": "abstention" if x["question_id"].endswith("_abs") else x["question_type"]})[system] = ok
            if i % 25 == 24:
                print(f"  {system} {i + 1}/{len(qs)}, {time.time() - t0:.0f} s", flush=True)
    (answer.LME / f"details_session_context_{len(qs)}.json").write_text(json.dumps(rows, indent=1))
    out = {"llm": answer.LLM, "k": int(k), "context_chars": answer.CONTEXT_CHARS, "questions": len(qs), "seconds": round(time.time() - t0),
           "answer_sessions_in_context": {s: round(float(np.mean(v)), 4) for s, v in used.items()}}
    for system in systems:
        by = {}
        for r in rows.values():
            by.setdefault(r["type"], []).append(r[system])
        out[system] = {"accuracy": round(sum(r[system] for r in rows.values()) / len(rows), 4), "by_type": {t: round(sum(v) / len(v), 4) for t, v in sorted(by.items())}}
    for system in systems[1:]:
        out[f"{system}_vs_varvo"] = {"better": sum(r[system] and not r["varvo"] for r in rows.values()), "worse": sum(r["varvo"] and not r[system] for r in rows.values())}
    return out


def mmr(order, rel, e, lam):
    """Maximal marginal relevance over ranked rows: each next pick maximises lam * relevance (scaled
    to 0..1) minus (1 - lam) * its highest cosine to a row already picked."""
    rel = (rel - rel.min()) / (rel.max() - rel.min() + 1e-9)
    picked, left = [], list(range(len(order)))
    while left:
        best = max(left, key=lambda j: lam * rel[j] - (1 - lam) * max((float(e[order[j]] @ e[order[p]]) for p in picked), default=0.0))
        picked.append(best)
        left.remove(best)
    return [order[j] for j in picked]


def lme_mmr(lams="1.0,0.9,0.8,0.7,0.5", depth="30"):
    """Diversity in the top k (MMR, as MemOS ranks): Varvo's top `depth` rounds of the 470 answerable
    LongMemEval-S questions reordered by MMR over their embeddings, counted by session as in
    lme_sessions, for all of them and for the multi-session questions, which need several."""
    runs = []
    for x in [x for x in answer.dataset() if "_abs" not in x["question_id"]]:
        rs = answer.rounds(x)
        e = answer.embeddings([t for _, t in rs])
        q = embed([x["question"]], QUERY_PREFIX)[0]
        store = fresh_store(f"lme-mmr-{x['question_id']}")
        ids = store.write_many([t for _, t in rs], e.tolist())
        pos = {i: j for j, i in enumerate(ids)}
        hits = store.recall(x["question"], q.tolist(), k=int(depth))
        store.close()
        runs.append((rs, e, [pos[h[0]] for h in hits], np.array([h[2] for h in hits]), x["answer_session_ids"], x["question_type"]))
    out = {"questions": len(runs), "depth": int(depth)}
    for lam in [float(v) for v in lams.split(",")]:
        rows = [([rs[i][0] for i in (order if lam == 1.0 else mmr(order, rel, e, lam))], gold, typ) for rs, e, order, rel, gold, typ in runs]
        out[f"lambda {lam}"] = {"all": scores([(r, g) for r, g, _ in rows]), "multi-session": scores([(r, g) for r, g, t in rows if t == "multi-session"])}
    return out


def lme_windows(slack="7"):
    """Would a window of dates help recall? LongMemEval-S questions naming a time ("last month", "three
    weeks ago", "last Thursday"): the time read by dateparser (many languages, no rules of ours),
    relative to the question's date, and whether every evidence session falls between it, less
    `slack` days, and the question. Session dates only: no model, no recall."""
    import datetime as dt
    import re

    from dateparser.search import search_dates

    day = lambda s: dt.datetime.strptime(s.split(" (")[0], "%Y/%m/%d")
    qs = [x for x in answer.dataset() if re.search(r"\bago\b|last (week|month|year|weekend|saturday|sunday|monday|tuesday|wednesday|thursday|friday)|yesterday", x["question"], re.I)]
    parsed = inside = 0
    gaps = []
    for x in qs:
        asked = day(x["question_date"])
        # dateparser also reads plain words ("did", "now") as dates: keep only relative times
        found = [d for s, d in search_dates(x["question"], settings={"RELATIVE_BASE": asked, "PREFER_DATES_FROM": "past"}) or [] if re.search(r"ago|last|yesterday", s, re.I)]
        if not found:
            continue
        parsed += 1
        gold = [day(d) for s, d in zip(x["haystack_session_ids"], x["haystack_dates"]) if s in x["answer_session_ids"]]
        inside += all(found[0] - dt.timedelta(days=int(slack)) <= g <= asked for g in gold)
        gaps += [(g - found[0]).days for g in gold]
    return {"questions_naming_a_time": len(qs), "read_as_a_date": parsed, "all_evidence_in_window": inside, "slack_days": int(slack), "evidence_day_minus_read_day": sorted(gaps)}


if __name__ == "__main__":  # a self-check of the counting, no data
    s = scores([(["a", "a", "b", "c"], ["b", "c"]), (["x", "y"], ["z"])], ks=(2,))
    assert s == {"recall_any@2": 0.5, "recall_all@2": 0.0, "found@2": 0.25, "rounds_any@2": 0.0}, s
    rs = [("a", "a0"), ("a", "a1"), ("a", "a2"), ("b", "b0"), ("b", "b1")]
    assert windows(rs, [4, 1], 100) == {0, 1, 2, 3, 4} and windows(rs, [1], 6) == {0, 1, 2} and windows(rs, [1], 5) == set()
    assert sessions(rs, [3, 0], 10) == {0, 1, 2, 3, 4} and sessions(rs, [3, 0], 9) == {3, 4} and sessions(rs, [3, 0], 4) == {3, 4}
    assert by_session(rs, {4, 0}, {"a": "2023/05/02", "b": "2023/05/01"}).startswith("### Session [2023/05/01]\nb1")
    e = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    assert mmr([0, 1, 2], np.array([3.0, 2.9, 2.0]), e, 0.5) == [0, 2, 1] and mmr([0, 1, 2], np.array([3.0, 2.9, 2.0]), e, 1.0) == [0, 1, 2]
    print("ok")
