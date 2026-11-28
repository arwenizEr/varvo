"""Routing between two session scores (THEORY, "Born-rule ranking"): a session's best single round
(max cosine) answers single facts best; the Born rule, the squared projection of the query on the
rank-8 subspace of the session's rounds, answers questions spread over a session best. Which to use
is chosen per question: by its true type (the ceiling), by a blend of the two scores, or by a router
that reads the question's words. Settings are chosen on half the questions and scored on the other.

    python3 bench/run.py route scores   # once: both scores for every session of LongMemEval-S, -M and LoCoMo
    python3 bench/run.py route eval
"""

import collections
import json
import math
import re

import numpy as np

from retrieval import DATA, QUERY_PREFIX, embed

OUT = DATA / "route"
RANK = 8
# question types whose answer is spread over a conversation, per data set
SPREAD = {"multi-session", "single-session-preference", "multi-hop", "open-domain"}


def _scores(groups, q):
    """(max cosine, Born rank-8) per session, from each session's unit rows."""
    mx, born = [], []
    for X in groups:
        c = X @ q
        mx.append(float(c.max()))
        w, V = np.linalg.eigh(X @ X.T)
        keep = w > 1e-6
        p2 = ((V[:, keep][:, ::-1].T @ c) ** 2) / w[keep][::-1]
        born.append(float(p2[:RANK].sum()))
    return mx, born


def scores():
    import answer
    from lme_m import OUT as M

    rows = []
    # LongMemEval-S
    qs = [x for x in answer.dataset() if "_abs" not in x["question_id"] and x["answer_session_ids"]]
    qe = embed([x["question"] for x in qs], QUERY_PREFIX)
    for x, q in zip(qs, qe):
        rs = answer.rounds(x)
        e = answer.embeddings([t for _, t in rs])
        by = collections.defaultdict(list)
        for (sid, _), v in zip(rs, e):
            by[sid].append(v)
        sids = list(by)
        mx, born = _scores([np.array(by[s]) for s in sids], q)
        rows.append({"set": "LongMemEval-S", "type": x["question_type"], "q": x["question"], "sids": sids, "max": mx, "born": born, "want": x["answer_session_ids"], "k": 5})
    # LongMemEval-M
    emb = np.load(M / "embeddings.npy", mmap_mode="r")
    qm = [json.loads(l) for l in open(M / "questions.jsonl")]
    qm = [x for x in qm if "_abs" not in x["question_id"] and x["answer_session_ids"]]
    qe = embed([x["question"] for x in qm], QUERY_PREFIX)
    for x, q in zip(qm, qe):
        by = collections.defaultdict(list)
        for sid, row in x["rounds"]:
            by[sid].append(row)
        sids = list(by)
        mx, born = _scores([np.asarray(emb[sorted(by[s])], dtype=np.float32) for s in sids], q)
        rows.append({"set": "LongMemEval-M", "type": x["question_type"], "q": x["question"], "sids": sids, "max": mx, "born": born, "want": x["answer_session_ids"], "k": 5})
    # LoCoMo
    names = {1: "multi-hop", 2: "temporal", 3: "open-domain", 4: "single-hop"}
    for c in json.load(open(DATA / "locomo10.json")):
        conv = c["conversation"]
        keys = [k for k in conv if k.startswith("session_") and isinstance(conv[k], list)]
        texts = [(k, t["text"]) for k in keys for t in conv[k]]
        E = embed([t for _, t in texts])
        by = collections.defaultdict(list)
        for (k, _), v in zip(texts, E):
            by[k].append(v)
        sids = list(by)
        groups = [np.array(by[s]) for s in sids]
        qa = [q for q in c["qa"] if q.get("category") in names and q.get("evidence")]
        for qq, v in zip(qa, embed([q["question"] for q in qa], QUERY_PREFIX)):
            want = sorted({f"session_{e.strip()[1:].split(':')[0]}" for x in qq["evidence"] for e in x.split(";") if e.strip().startswith("D")} & set(sids))
            if want:
                mx, born = _scores(groups, v)
                rows.append({"set": "LoCoMo", "type": names[qq["category"]], "q": qq["question"], "sids": sids, "max": mx, "born": born, "want": want, "k": 3})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "scores.json").write_text(json.dumps(rows))
    return {"questions": len(rows), "by_set": dict(collections.Counter(r["set"] for r in rows))}


def found(r, s):
    top = {r["sids"][i] for i in np.argsort(-np.asarray(s), kind="stable")[: r["k"]]}
    return len(top & set(r["want"])) / len(r["want"])


# words that ask for something spread over a conversation: counting, everything about, a preference
CUES = re.compile(r"\b(how many|how much (?:total|in total|altogether)|total|in total|altogether|all (?:the )?|every|each|times|list|both|so far|recommend|suggest|any (?:tips|advice|ideas)|what (?:should|could|can) i|ideas? for|which .* (?:or|vs)|compare|across|different)\b", re.I)


def routed(r, how, lam=0.5):
    mx, born = np.asarray(r["max"]), np.sqrt(np.asarray(r["born"]))
    if how == "max":
        return mx
    if how == "born":
        return born
    if how == "oracle":
        return born if r["type"] in SPREAD else mx
    if how == "blend":
        return (1 - lam) * mx + lam * born
    if how == "cues":
        return born if CUES.search(r["q"]) else mx
    raise ValueError(how)


def _sign(a, b):
    w, l = int(np.sum(a > b)), int(np.sum(a < b))
    n = w + l
    return w, l, round(min(1, 2 * sum(math.comb(n, i) for i in range(min(w, l) + 1)) / 2**n), 4) if n else 1.0


def eval(seed="0"):
    rows = json.loads((OUT / "scores.json").read_text())
    rng = np.random.default_rng(int(seed))
    tune = set(rng.permutation(len(rows))[: len(rows) // 2].tolist())
    test = [i for i in range(len(rows)) if i not in tune]
    lams = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
    lam = max(lams, key=lambda l: np.mean([found(rows[i], routed(rows[i], "blend", l)) for i in tune]))
    out = {"blend weight chosen on the tuning half": lam, "held_out": {}}
    base = {}
    for how in ("max", "born", "oracle", "blend", "cues"):
        per = collections.defaultdict(list)
        for i in test:
            per[rows[i]["set"]].append(found(rows[i], routed(rows[i], how, lam)))
            per["all"].append(per[rows[i]["set"]][-1])
        out["held_out"][how] = {k: round(float(np.mean(v)), 4) for k, v in per.items()}
        if how == "max":
            base = {k: np.array(v) for k, v in per.items()}
        else:
            out["held_out"][how]["vs max (better, worse, p)"] = _sign(np.array(per["all"]), base["all"])
        print(f"{how:7}", out["held_out"][how], flush=True)
    spread = [CUES.search(rows[i]["q"]) is not None for i in test]
    truth = [rows[i]["type"] in SPREAD for i in test]
    out["cue router: spread questions caught"] = round(sum(s and t for s, t in zip(spread, truth)) / max(1, sum(truth)), 3)
    out["cue router: single-fact questions sent to born"] = round(sum(s and not t for s, t in zip(spread, truth)) / max(1, len(truth) - sum(truth)), 3)
    print({k: v for k, v in out.items() if k.startswith("cue")})
    return out


def route(which="eval", *args):
    return {"scores": scores, "eval": eval}[which](*args)
