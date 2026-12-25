"""Experiments that test claims in docs/THEORY.md on the 221k real sentence embeddings (bge-small).

`bench/run.py theory estimators`: how far each compressed code's score estimate is from the
exact one, recall@10 after reranking the top R exactly, and the 2-delta stopping rule (Claim 1).
`bench/run.py theory probes`: how many clusters a recall must read for a target recall as the
number of clusters grows at a fixed cluster size (Conjecture 2).
`bench/run.py theory cache`: hit ratios of LRU, CLOCK and 2Q over traces of the clusters recall
reads, for looped, random and Zipf-ordered queries (Claim 3).
"""
import heapq
import time

import numpy as np
from retrieval import setup

K = 10


def rotation(d, seed=0):
    q, r = np.linalg.qr(np.random.default_rng(seed).normal(size=(d, d)))
    return (q * np.sign(np.diag(r))).astype(np.float32)


def uniform_codes(Y, bits):
    """Per-vector uniform quantization of the rotated coordinates to `bits`, decoded back."""
    lo, hi = Y.min(1, keepdims=True), Y.max(1, keepdims=True)
    levels = 2**bits - 1
    step = (hi - lo) / levels
    return (np.round((Y - lo) / step) * step + lo).astype(np.float32)


def int8_codes(Y):
    """Symmetric per-vector int8, as Varvo stores vectors (rotated, then scaled to the largest)."""
    s = np.abs(Y).max(1, keepdims=True) / 127
    return (np.round(Y / s) * s).astype(np.float32)


def estimators():
    """Claim 1: rerank depth from the error bound. For each code: bytes per vector, the error of
    its score estimate, recall@10 after an exact rerank of the top R, and the stopping rule."""
    _, emb, _, _, qemb, exact = setup()
    X, Q = emb.astype(np.float32), qemb.astype(np.float32)
    n, d = X.shape
    R = rotation(d)
    Y, QR = X @ R.T, Q @ R.T
    sign = np.sign(Y).astype(np.float32) / np.sqrt(d)
    rabitq_norm = (sign * Y).sum(1)  # <o, Rx>: RaBitQ's unbiased estimator divides by it
    schemes = {
        "int8": (int8_codes(Y), d + 4),
        "4-bit": (uniform_codes(Y, 4), d // 2 + 8),
        "2-bit": (uniform_codes(Y, 2), d // 4 + 8),
        "1-bit RaBitQ": (None, d // 8 + 4),
    }
    half = len(Q) // 2  # the bound is calibrated on one half of the queries, tested on the other
    out = {"memories": n, "dims": d, "k": K, "schemes": {}}
    depths = (10, 20, 50, 100, 200, 500, 1000)
    for name, (codes, nbytes) in schemes.items():
        t0 = time.perf_counter()
        errors, found, stop_found, stop_depth = [], {r: 0 for r in depths}, 0, []
        for qs in range(0, len(Q), 50):
            qb = QR[qs:qs + 50]
            est = (qb @ sign.T) / rabitq_norm if codes is None else qb @ codes.T
            true = Q[qs:qs + 50] @ X.T
            err = est - true
            for j in range(len(qb)):
                qi = qs + j
                order = np.argsort(-est[j])[:max(depths) * 4]
                want = set(exact[qi].tolist())
                for r in depths:
                    top = order[:r][np.argsort(-true[j][order[:r]])[:K]]
                    found[r] += len(want & set(top.tolist()))
                if qi < half:
                    # errors near the top matter: the true top 1000 of each calibration query
                    near = np.argpartition(-true[j], 1000)[:1000]
                    errors.append(np.abs(err[j][near]))
            if qs + 50 == half or (qs < half <= qs + 50):
                delta = float(np.quantile(np.concatenate(errors), 0.999))
            if qs + 50 > half:
                for j in range(len(qb)):
                    qi = qs + j
                    if qi < half:
                        continue
                    # Claim 1's rule: rerank in estimate order until the estimate falls 2*delta
                    # below the k-th best exact score found so far
                    order, best, r = np.argsort(-est[j]), [], 0  # best: a min-heap of the k best exact scores
                    for i in order:
                        if len(best) == K and est[j][i] < best[0] - 2 * delta:
                            break
                        heapq.heappush(best, float(true[j][i])) if len(best) < K else heapq.heappushpop(best, float(true[j][i]))
                        r += 1
                    top = order[:r][np.argsort(-true[j][order[:r]])[:K]]
                    stop_found += len(set(exact[qi].tolist()) & set(top.tolist()))
                    stop_depth.append(r)
        if codes is None:
            # RaBitQ's own bound per vector: eps0 * sqrt(1 - <o,x>^2) / (<o,x> sqrt(d - 1)), eps0 1.9.
            # Claim 1b: go through candidates by upper bound est + bound; stop once one is below b.
            bound = 1.9 * np.sqrt(np.maximum(1 - rabitq_norm**2, 0)) / (rabitq_norm * np.sqrt(d - 1))
            pv_found, pv_depth = 0, []
            for qi in range(half, len(Q)):
                est = (QR[qi] @ sign.T) / rabitq_norm
                true = Q[qi] @ X.T
                upper = est + bound
                order, best, r = np.argsort(-upper), [], 0
                for i in order:
                    if len(best) == K and upper[i] < best[0]:
                        break
                    heapq.heappush(best, float(true[i])) if len(best) < K else heapq.heappushpop(best, float(true[i]))
                    r += 1
                top = order[:r][np.argsort(-true[order[:r]])[:K]]
                pv_found += len(set(exact[qi].tolist()) & set(top.tolist()))
                pv_depth.append(r)
            per_vector = {"recall_at_10": round(pv_found / (K * (len(Q) - half)), 4), "mean_depth": round(float(np.mean(pv_depth)), 1), "p99_depth": int(np.quantile(pv_depth, 0.99)), "mean_bound": round(float(bound.mean()), 4)}
        else:
            per_vector = None
        out["schemes"][name] = {
            "per_vector_bound_stop_rule": per_vector,
            "bytes_per_vector": nbytes,
            "error_p999_near_top": round(delta, 4),
            "recall_at_10_by_rerank_depth": {r: round(found[r] / (K * len(Q)), 4) for r in depths},
            "stop_rule": {"recall_at_10": round(stop_found / (K * (len(Q) - half)), 4), "mean_depth": round(float(np.mean(stop_depth)), 1), "p99_depth": int(np.quantile(stop_depth, 0.99))},
            "seconds": round(time.perf_counter() - t0, 1),
        }
        print(name, out["schemes"][name], flush=True)
    return out


def probes(cluster_size="576"):
    """Conjecture 2: at a fixed cluster size, the clusters a recall must read for a target recall
    grow with the log of the number of clusters, not a power of it. k-means on growing subsets
    of the real embeddings; recall counts the exact top 10 found in the clusters read."""
    from sklearn.cluster import MiniBatchKMeans

    _, emb, _, _, qemb, _ = setup()
    X, Q = emb.astype(np.float32), qemb.astype(np.float32)
    s = int(cluster_size)
    rng = np.random.default_rng(0)
    rows = []
    for n in (len(X) // 16, len(X) // 8, len(X) // 4, len(X) // 2, len(X)):
        sub = X[rng.permutation(len(X))[:n]] if n < len(X) else X
        c = max(4, n // s)
        km = MiniBatchKMeans(n_clusters=c, batch_size=8192, n_init=1, random_state=0, max_iter=50).fit(sub)
        labels, cents = km.labels_, km.cluster_centers_.astype(np.float32)
        truth = np.argsort(-(Q @ sub.T), axis=1)[:, :K]
        rank = np.argsort(-(Q @ cents.T), axis=1)  # clusters in the order a recall reads them
        pos = np.empty_like(rank)
        pos[np.arange(len(Q))[:, None], rank] = np.arange(c)[None, :]
        # the probe each true neighbour needs: its cluster's position in the read order, plus one
        need = np.take_along_axis(pos, labels[truth], axis=1) + 1
        curve = {p: float((need <= p).mean()) for p in range(1, c + 1)}
        first = lambda target: next(p for p in range(1, c + 1) if curve[p] >= target)
        rows.append({"memories": n, "clusters": c, "probe_for_90": first(0.90), "probe_for_95": first(0.95), "probe_for_99": first(0.99), "recall_at_probe": {p: round(curve[p], 4) for p in (1, 4, 8, 16, 32, 64) if p <= c}})
        print(rows[-1], flush=True)
    fits = {}
    for t in ("probe_for_90", "probe_for_95"):
        C = np.array([r["clusters"] for r in rows], float)
        P = np.array([r[t] for r in rows], float)
        a, b = np.polyfit(np.log(C), P, 1)  # P = a ln C + b
        log_err = float(np.abs(a * np.log(C) + b - P).mean())
        alpha, lb = np.polyfit(np.log(C), np.log(P), 1)  # P = e^lb C^alpha
        pow_err = float(np.abs(np.exp(lb) * C**alpha - P).mean())
        fits[t] = {"log_law": {"a": round(float(a), 2), "b": round(float(b), 2), "mean_abs_error": round(log_err, 2)}, "power_law": {"alpha": round(float(alpha), 3), "mean_abs_error": round(pow_err, 2)}}
    return {"cluster_size": s, "queries": len(Q), "sizes": rows, "fits": fits}


def simulate(trace, sizes, cap, policy):
    """Hit ratio, by bytes, of a cache of `cap` bytes over `trace` (cluster numbers, each read
    whole, of `sizes[c]` bytes) under LRU, CLOCK or 2Q (a first-in queue for clusters seen once,
    promoted to an LRU part on a second use: scan-resistant)."""
    from collections import OrderedDict

    hit = total = 0
    if policy == "lru":
        held, used = OrderedDict(), 0
        for c in trace:
            total += sizes[c]
            if c in held:
                hit += sizes[c]
                held.move_to_end(c)
                continue
            held[c] = True
            used += sizes[c]
            while used > cap:
                used -= sizes[held.popitem(last=False)[0]]
    elif policy == "clock":
        ring, ref, hand, used = [], {}, 0, 0
        for c in trace:
            total += sizes[c]
            if c in ref:
                hit += sizes[c]
                ref[c] = True
                continue
            ring.append(c)
            ref[c] = False
            used += sizes[c]
            while used > cap and ring:
                hand %= len(ring)
                v = ring[hand]
                if ref[v]:
                    ref[v] = False
                    hand += 1
                    continue
                ring.pop(hand)
                del ref[v]
                used -= sizes[v]
    else:  # 2Q: a quarter of the space for first uses, the rest for clusters used again
        once, hot, ghost = OrderedDict(), OrderedDict(), OrderedDict()
        used_once = used_hot = 0
        for c in trace:
            total += sizes[c]
            if c in hot:
                hit += sizes[c]
                hot.move_to_end(c)
                continue
            if c in once:
                hit += sizes[c]
                continue
            if c in ghost:  # used again soon after it left: it is hot
                del ghost[c]
                hot[c] = True
                used_hot += sizes[c]
            else:
                once[c] = True
                used_once += sizes[c]
            while used_once > cap // 4 and once:
                v, _ = once.popitem(last=False)
                used_once -= sizes[v]
                ghost[v] = True
                if len(ghost) > 4 * len(sizes):
                    ghost.popitem(last=False)
            while used_hot > cap - min(used_once, cap // 4) and hot:
                used_hot -= sizes[hot.popitem(last=False)[0]]
    return hit / max(total, 1)


def cache(probe="12"):
    """Claim 3: a loop over more than the cache holds gets no hits under LRU, so the encryption
    benchmark's 64 MiB result (the same 500 queries, twice) is its worst case. Real queries repeat
    topics. Traces of the clusters recall reads, three orders of queries, three policies."""
    from sklearn.cluster import MiniBatchKMeans

    _, emb, _, _, qemb, _ = setup()
    X, Q = emb.astype(np.float32), qemb.astype(np.float32)
    c = len(X) // 576
    km = MiniBatchKMeans(n_clusters=c, batch_size=8192, n_init=1, random_state=0, max_iter=50).fit(X)
    sizes = np.bincount(km.labels_, minlength=c) * (X.shape[1] + 4)  # an int8 vectors section
    reads = np.argsort(-(Q @ km.cluster_centers_.astype(np.float32).T), axis=1)[:, :int(probe)]
    rng = np.random.default_rng(0)
    zipf = rng.zipf(1.2, 20000) % len(Q)  # a few topics asked often, most rarely
    orders = {"the benchmark's loop": np.tile(np.arange(len(Q)), 4), "random": rng.integers(0, len(Q), 20000), "zipf 1.2": zipf}
    whole = int(sizes.sum())
    out = {"clusters": c, "probe": int(probe), "vectors_mb": round(whole / 1e6, 1), "hit_ratio": {}}
    for name, order in orders.items():
        trace = reads[order].ravel()
        out["hit_ratio"][name] = {f"{share:.0%} of vectors": {pol: round(simulate(trace, sizes, int(whole * share), pol), 3) for pol in ("lru", "clock", "2q")} for share in (0.25, 0.5, 0.75)}
        print(name, out["hit_ratio"][name], flush=True)
    return out


def two_level():
    """Claim 1b inside clusters, as Varvo would use it: for each probe, (a) score every candidate in
    the clusters read from int8, as today, against (b) 1-bit RaBitQ estimates over the same
    candidates, then int8 rescoring in order of upper bound until the per-vector stop rule. Recall@10
    against the global exact top 10, and the bytes each reads per recall."""
    from sklearn.cluster import MiniBatchKMeans

    _, emb, _, _, qemb, exact = setup()
    X, Q = emb.astype(np.float32), qemb.astype(np.float32)
    n, d = X.shape
    km = MiniBatchKMeans(n_clusters=n // 576, batch_size=8192, n_init=1, random_state=0, max_iter=50).fit(X)
    labels, cents = km.labels_, km.cluster_centers_.astype(np.float32)
    members = [np.flatnonzero(labels == c) for c in range(len(cents))]
    R = rotation(d)
    Y, QR = X @ R.T, Q @ R.T
    i8 = int8_codes(Y)
    sign = np.sign(Y).astype(np.float32) / np.sqrt(d)
    norm = (sign * Y).sum(1)
    bound = 1.9 * np.sqrt(np.maximum(1 - norm**2, 0)) / (norm * np.sqrt(d - 1))
    order_c = np.argsort(-(Q @ cents.T), axis=1)
    rows = []
    for p in (6, 12, 24, 48, 96):
        a_found = b_found = 0
        a_bytes = b_bytes = 0
        for qi in range(len(Q)):
            cand = np.concatenate([members[c] for c in order_c[qi, :p]])
            want = set(exact[qi].tolist())
            sc = QR[qi] @ i8[cand].T  # (a): every candidate from int8
            a_found += len(want & set(cand[np.argsort(-sc)[:K]].tolist()))
            a_bytes += len(cand) * (d + 4)
            est = (QR[qi] @ sign[cand].T) / norm[cand]  # (b): 1-bit estimates, then the stop rule
            upper = est + bound[cand]
            best, picked = [], []
            for j in np.argsort(-upper):
                if len(best) == K and upper[j] < best[0][0]:
                    break
                s_j = float(QR[qi] @ i8[cand[j]])
                heapq.heappush(best, (s_j, int(cand[j]))) if len(best) < K else heapq.heappushpop(best, (s_j, int(cand[j])))
                picked.append(j)
            b_found += len(want & {i for _, i in best})
            b_bytes += len(cand) * (d // 8 + 4) + len(picked) * (d + 4)
        rows.append({"probe": p, "int8_scan": {"recall_at_10": round(a_found / (K * len(Q)), 4), "kb_read": round(a_bytes / len(Q) / 1e3, 1)}, "rabitq_then_int8": {"recall_at_10": round(b_found / (K * len(Q)), 4), "kb_read": round(b_bytes / len(Q) / 1e3, 1)}})
        print(rows[-1], flush=True)
    return {"clusters": len(cents), "queries": len(Q), "by_probe": rows}


def fade(seed="0"):
    """Proposition 4 on LoCoMo: each turn a memory; to save a share of the bytes, faded turns keep a
    quarter of their text. Which turns stay verbatim for the questions still to come? Questions
    are split at random: half are history (each use of a turn as evidence is an access), half
    the future that is scored. A turn's chance of use is estimated from ACT-R activation over its
    accesses (written at its turn index; history uses at the end). Orders compared: weakest first
    (today's threshold), Proposition 4's (least probability per byte saved first), random, and an
    oracle that knows the future uses."""
    import json
    from retrieval import DATA

    rng = np.random.default_rng(int(seed))
    convs = json.load(open(DATA / "locomo10.json"))
    rows = {"budgets": {}, "turns": 0, "future_questions": 0}
    shares = (0.1, 0.2, 0.3, 0.4, 0.5)
    tally = {sh: {p: [0, 0] for p in ("weakest first", "proposition 4", "random", "oracle")} for sh in shares}
    for c in convs:
        turns = [t for k, v in c["conversation"].items() if k.startswith("session_") and isinstance(v, list) for t in v]
        idx = {t["dia_id"]: i for i, t in enumerate(turns)}
        length = np.array([len(t["text"]) for t in turns], float)
        qa = [q for q in c["qa"] if q.get("evidence") and all(e in idx for e in q["evidence"])]
        hist = rng.random(len(qa)) < 0.5
        uses = np.zeros(len(turns))
        for q, h in zip(qa, hist):
            if h:
                for e in q["evidence"]:
                    uses[idx[e]] += 1
        future = [q for q, h in zip(qa, hist) if not h]
        rows["turns"] += len(turns)
        rows["future_questions"] += len(future)
        now, d = len(turns) + 1, 0.5
        # ACT-R base level: written at its index, each history use at the end (age 1)
        act = np.log((now - np.arange(len(turns))) ** -d + uses * 1.0 ** -d)
        p = 1 / (1 + np.exp(-(act - np.median(act)) / 0.5))  # a chance of use, monotone in activation
        saved_per = 0.75 * length  # a fade keeps a quarter
        true_use = np.zeros(len(turns))
        for q in future:
            for e in q["evidence"]:
                true_use[idx[e]] += 1
        orders = {
            "weakest first": np.argsort(act, kind="stable"),
            "proposition 4": np.argsort(p / saved_per, kind="stable"),
            "random": rng.permutation(len(turns)),
            "oracle": np.argsort(true_use / saved_per, kind="stable"),
        }
        for sh in shares:
            need = sh * length.sum()
            for name, order in orders.items():
                faded, got = np.zeros(len(turns), bool), 0.0
                for i in order:
                    if got >= need:
                        break
                    faded[i] = True
                    got += saved_per[i]
                ok = sum(1 for q in future if not any(faded[idx[e]] for e in q["evidence"]))
                tally[sh][name][0] += ok
                tally[sh][name][1] += len(future)
    for sh in shares:
        rows["budgets"][f"{sh:.0%} of bytes saved"] = {k: round(v[0] / v[1], 4) for k, v in tally[sh].items()}
        print(sh, rows["budgets"][f"{sh:.0%} of bytes saved"], flush=True)
    return rows


def fade_uses(seeds="0,1,2", k="10"):
    """Should a recall count as a use of everything it returns, or only of what was used? Proposition
    4's LoCoMo set-up, weakest first, with the history questions' accesses counted three ways:
    each turn retrieved in their top `k` (what Varvo does today: every returned memory counts),
    only the evidence among those (what an agent citing its sources would report), and the
    evidence whether retrieved or not (the bound). Retrieval is exact cosine over the bench's
    embeddings, close to Varvo's recall. Scored as before: future questions whose evidence all
    stays verbatim, at each share of bytes saved."""
    import json
    from retrieval import DATA, QUERY_PREFIX, embed

    convs = json.load(open(DATA / "locomo10.json"))
    shares = (0.1, 0.2, 0.3, 0.5)
    ways = ("returned", "used among returned", "evidence (bound)", "no history")
    tally = {sh: {w: [0, 0] for w in ways} for sh in shares}
    data = []
    for c in convs:
        turns = [t for k_, v in c["conversation"].items() if k_.startswith("session_") and isinstance(v, list) for t in v]
        idx = {t["dia_id"]: i for i, t in enumerate(turns)}
        qa = [q for q in c["qa"] if q.get("evidence") and all(e in idx for e in q["evidence"])]
        top = np.argsort(-(embed([q["question"] for q in qa], QUERY_PREFIX) @ embed([t["text"] for t in turns]).T), axis=1)[:, : int(k)]
        data.append((turns, idx, qa, top))
    for seed in map(int, seeds.split(",")):
        rng = np.random.default_rng(seed)
        for turns, idx, qa, top in data:
            length = np.array([len(t["text"]) for t in turns], float)
            hist = rng.random(len(qa)) < 0.5
            uses = {w: np.zeros(len(turns)) for w in ways}
            for qi, q in enumerate(qa):
                if not hist[qi]:
                    continue
                ev = {idx[e] for e in q["evidence"]}
                for i in top[qi]:
                    uses["returned"][i] += 1
                    uses["used among returned"][i] += i in ev
                for i in ev:
                    uses["evidence (bound)"][i] += 1
            future = [q for q, h in zip(qa, hist) if not h]
            now = len(turns) + 1
            for w in ways:
                act = np.log((now - np.arange(len(turns))) ** -0.5 + uses[w])
                order = np.argsort(act, kind="stable")
                for sh in shares:
                    faded, got, need = np.zeros(len(turns), bool), 0.0, sh * length.sum()
                    for i in order:
                        if got >= need:
                            break
                        faded[i] = True
                        got += 0.75 * length[i]
                    tally[sh][w][0] += sum(1 for q in future if not any(faded[idx[e]] for e in q["evidence"]))
                    tally[sh][w][1] += len(future)
    out = {"k": int(k), "seeds": seeds, "budgets": {}}
    for sh in shares:
        out["budgets"][f"{sh:.0%} of bytes saved"] = {w: round(v[0] / v[1], 4) for w, v in tally[sh].items()}
        print(sh, out["budgets"][f"{sh:.0%} of bytes saved"], flush=True)
    return out


def theory(which="estimators", *args):
    """bench/run.py theory estimators | probes [cluster_size] | cache [probe] | two_level | fade [seed] | fade_uses [seeds] [k]"""
    return {"estimators": estimators, "probes": probes, "cache": cache, "two_level": two_level, "fade": fade, "fade_uses": fade_uses}[which](*args)
