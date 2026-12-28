"""Quantum ideas tested on Varvo's data, classically (THEORY, "Quantum experiments").

  born   - quantum probability ranking: a session's relevance is the Born rule, the squared length of
           the query's projection onto the subspace its rounds span (rank r), or the density matrix
           of its rounds (q·ρ·q); against its best round, its mean, and Varvo. LongMemEval-S, no LLM.
  qubo   - context selection as a QUBO (relevance, redundancy, a length budget), the problem class a
           quantum annealer solves, solved by simulated annealing (its classical counterpart); against
           greedy top-k and MMR. The redundancy weight is tuned on half the questions, scored on the
           other half. LongMemEval-S, no LLM.
  grover - how many oracle calls quantum minimum finding (Durr-Hoyer, over BBHT's Grover search with
           an unknown number of marked items) needs on real query scores, simulated exactly from its
           success probabilities, against the distances Varvo computes. LongMemEval-M, 1.23M rounds.

    python3 bench/run.py quantum born
"""

import collections
import math

import numpy as np

import answer
from retrieval import QUERY_PREFIX, embed


def _questions(n):
    qs = [x for x in answer.dataset() if "_abs" not in x["question_id"] and x["answer_session_ids"]]
    return answer.sample(qs, int(n))


def _rounds(x):
    rs = answer.rounds(x)
    e = answer.embeddings([t for _, t in rs])
    return rs, e


def born(n="500", ranks="1,2,4,8"):
    qs = _questions(n)
    qe = embed([x["question"] for x in qs], QUERY_PREFIX)
    ranks = [int(r) for r in ranks.split(",")]
    methods = ["best round (max)", "mean", "density q·ρ·q"] + [f"born, rank {r}" for r in ranks] + ["born, full span"]
    hits = {m: collections.defaultdict(list) for m in methods}
    for x, q in zip(qs, qe):
        rs, e = _rounds(x)
        by = collections.defaultdict(list)
        for (sid, _), v in zip(rs, e):
            by[sid].append(v)
        sids = list(by)
        score = {m: [] for m in methods}
        for sid in sids:
            E = np.array(by[sid])  # rounds x 384, unit rows
            c = E @ q
            score["best round (max)"].append(c.max())
            score["mean"].append(c.mean())
            score["density q·ρ·q"].append(float(np.mean(c**2)))  # ρ = mean of |e><e|
            U, S, _ = np.linalg.svd(E.T, full_matrices=False)
            proj = U.T @ q
            for r in ranks:
                score[f"born, rank {r}"].append(float(np.sum(proj[: min(r, len(S))] ** 2)))
            score["born, full span"].append(float(np.sum(proj[: int(np.sum(S > 1e-6))] ** 2)))
        want = set(x["answer_session_ids"])
        for m in methods:
            order = [sids[i] for i in np.argsort(-np.array(score[m]), kind="stable")]
            for k in (1, 3, 5):
                hits[m][k].append(len(want & set(order[:k])) / len(want))
    out = {"questions": len(qs), "answer sessions found in the top k sessions": {m: {f"top {k}": round(float(np.mean(v)), 4) for k, v in hits[m].items()} for m in methods}}
    for m in methods:
        print(f"{m:22}", out["answer sessions found in the top k sessions"][m], flush=True)
    return out


def _anneal(s, sim, length, budget, lam, rng, steps=3000):
    """Minimizes E(x) = -Σ s_i x_i + λ Σ_{i<j} sim_ij x_i x_j + μ·max(0, Σ ℓ_i x_i - B)² by
    single-flip simulated annealing from the greedy fill; returns the best feasible selection."""
    mu = 4.0 / budget**2

    def energy(x):
        over = max(0.0, length @ x - budget)
        return -s @ x + lam * (x @ sim @ x - np.sum(np.diag(sim) * x)) / 2 + mu * over**2

    x = np.zeros(len(s))
    for i in np.argsort(-s):
        if length @ x + length[i] <= budget:
            x[i] = 1
    best, best_e, e = x.copy(), energy(x), energy(x)
    for t in range(steps):
        temp = 0.3 * (1 - t / steps) + 1e-3
        i = rng.integers(len(s))
        x[i] = 1 - x[i]
        e2 = energy(x)
        if e2 <= e or rng.random() < math.exp(-(e2 - e) / temp):
            e = e2
            if length @ x <= budget and e < best_e:
                best, best_e = x.copy(), e
        else:
            x[i] = 1 - x[i]
    return best


def _mmr(s, sim, length, budget, lam):
    chosen, used = [], 0.0
    left = list(range(len(s)))
    while left:
        gain = [s[i] - lam * (max(sim[i, j] for j in chosen) if chosen else 0) for i in left]
        i = left[int(np.argmax(gain))]
        left.remove(i)
        if used + length[i] <= budget:
            chosen.append(i)
            used += length[i]
    x = np.zeros(len(s))
    x[chosen] = 1
    return x


def qubo(n="500", candidates="40", budget="16000", seed="0"):
    qs = _questions(n)
    qe = embed([x["question"] for x in qs], QUERY_PREFIX)
    rng = np.random.default_rng(int(seed))
    tune = set(rng.permutation(len(qs))[: len(qs) // 2].tolist())
    lams = [0.0, 0.1, 0.2, 0.3, 0.5, 0.8]
    B, C = float(budget), int(candidates)
    rows = []  # per question: method -> share of answer sessions covered
    for qi, (x, q) in enumerate(zip(qs, qe)):
        rs, e = _rounds(x)
        top = np.argsort(-(e @ q))[:C]
        s, E = (e[top] @ q), e[top]
        sim = E @ E.T
        length = np.array([len(rs[i][1]) for i in top], float)
        sess = [rs[i][0] for i in top]
        want = set(x["answer_session_ids"])
        cover = lambda sel: len(want & {sess[i] for i in np.flatnonzero(sel)}) / len(want)
        row = {"greedy top-k": cover(_mmr(s, sim, length, B, 0.0))}
        for lam in lams[1:]:
            row[f"mmr {lam}"] = cover(_mmr(s, sim, length, B, lam))
            row[f"qubo {lam}"] = cover(_anneal(s, sim, length, B, lam, rng))
        rows.append((qi in tune, x["question_type"], row))
    out = {"questions": len(qs), "budget_chars": B, "candidates": C}
    for kind in ("mmr", "qubo"):
        tuned = max(lams[1:], key=lambda l: np.mean([r[f"{kind} {l}"] for t, _, r in rows if t]))
        out[f"{kind}: weight chosen on the tuning half"] = tuned
        out[f"{kind}: held-out coverage"] = round(float(np.mean([r[f"{kind} {tuned}"] for t, _, r in rows if not t])), 4)
        out[f"{kind}: held-out multi-session"] = round(float(np.mean([r[f"{kind} {tuned}"] for t, ty, r in rows if not t and ty == "multi-session"])), 4)
    out["greedy: held-out coverage"] = round(float(np.mean([r["greedy top-k"] for t, _, r in rows if not t])), 4)
    out["greedy: held-out multi-session"] = round(float(np.mean([r["greedy top-k"] for t, ty, r in rows if not t and ty == "multi-session"])), 4)
    for k, v in out.items():
        print(f"{k}: {v}", flush=True)
    return out


def _durr_hoyer(scores, rng):
    """Oracle calls quantum minimum finding (here: maximum score) makes, simulated exactly: BBHT's
    search for an element better than the threshold, with λ = 6/5, succeeds with probability
    sin²((2j+1)θ), θ = asin(√(t/N)). Counts calls until the true best is held (generous to the
    quantum side: the real algorithm runs on for its full budget, not knowing it is done)."""
    N = len(scores)
    order = np.sort(scores)
    y = scores[rng.integers(N)]
    calls = 0
    while True:
        t = N - np.searchsorted(order, y, side="right")  # elements better than the threshold
        if t == 0:
            return calls
        theta, m = math.asin(math.sqrt(t / N)), 1.0
        while True:
            j = int(rng.integers(int(m)))
            calls += j + 1  # j Grover iterations, then one call to check the measured element
            if rng.random() < math.sin((2 * j + 1) * theta) ** 2:
                better = order[N - t :]
                y = better[rng.integers(t)]
                break
            m = min(6 / 5 * m, math.sqrt(N))


def grover(queries="50", sizes="1000,10000,100000,1000000", seed="0"):
    from lme_m import OUT

    emb = np.load(OUT / "embeddings.npy", mmap_mode="r")
    rng = np.random.default_rng(int(seed))
    q = emb[rng.choice(len(emb), int(queries), replace=False)]  # stored rounds as queries: realistic score spreads
    out = {"sizes": {}}
    for N in [int(s) for s in sizes.split(",")]:
        idx = np.sort(rng.choice(len(emb), N, replace=False))
        X = np.asarray(emb[idx])
        calls = []
        for v in q:
            sc = X @ v
            calls.append(_durr_hoyer(sc, rng))
        top10 = 10 * float(np.mean(calls))  # ten minimum findings, each excluding the ones found: an upper estimate
        out["sizes"][N] = {"top1_oracle_calls_mean": round(float(np.mean(calls))), "top1_per_sqrtN": round(float(np.mean(calls)) / math.sqrt(N), 2), "top10_upper": round(top10), "classical_exhaustive": N, "varvo_scored_at_3.9pct": round(0.039 * N)}
        print(N, out["sizes"][N], flush=True)
    return out


def quantum(which="born", *args):
    return {"born": born, "qubo": qubo, "grover": grover}[which](*args)
