"""How recall cost and quality change as a store grows: 221k real sentence embeddings, then 1M and
3M, made by blending each real vector with one of its 50 nearest real neighbours plus slight noise,
so new points stay on the shape of real embedding space. Same 500 real queries throughout; the
exact top 10 comes from a chunked brute-force search. No GPU: the embeddings are already cached.
"""
import time
import numpy as np
import silt_memory
from retrieval import DATA, MODEL, setup


def neighbours(X, k=50, chunk=4096):
    out = np.empty((len(X), k), dtype=np.int32)
    for s in range(0, len(X), chunk):
        sims = X[s:s + chunk] @ X.T
        out[s:s + chunk] = np.argpartition(-sims, k + 1, axis=1)[:, 1:k + 1]
    return out


def grow(X, nb, n, seed=0):
    """n vectors: X itself, then blends of a real vector and one of its neighbours."""
    rng = np.random.default_rng(seed)
    extra = n - len(X)
    i = rng.integers(0, len(X), extra)
    j = nb[i, rng.integers(0, nb.shape[1], extra)]
    a = rng.uniform(0.25, 0.75, (extra, 1)).astype(np.float32)
    Y = a * X[i] + (1 - a) * X[j] + rng.normal(0, 0.01, (extra, X.shape[1])).astype(np.float32)
    Y /= np.linalg.norm(Y, axis=1, keepdims=True)
    return np.concatenate([X, Y])


def exact_top10(V, Q, chunk=500_000):
    best_s, best_i = np.full((len(Q), 10), -np.inf, dtype=np.float32), np.zeros((len(Q), 10), dtype=np.int64)
    for s in range(0, len(V), chunk):
        sims = Q @ V[s:s + chunk].T
        top = np.argpartition(-sims, 10, axis=1)[:, :10]
        cand_s = np.concatenate([best_s, np.take_along_axis(sims, top, 1)], 1)
        cand_i = np.concatenate([best_i, top + s], 1)
        keep = np.argsort(-cand_s, axis=1)[:, :10]
        best_s, best_i = np.take_along_axis(cand_s, keep, 1), np.take_along_axis(cand_i, keep, 1)
    return [set(r) for r in best_i.tolist()]


def scale(*sizes):
    """bench/run.py scale [n ...]: recall@10 and recall time at each store size (default 221k, 1M, 3M)."""
    _, emb, _, _, qemb, _ = setup()
    X, Q = emb.astype(np.float32), qemb.astype(np.float32)
    sizes = [int(s) for s in sizes] or [len(X), 1_000_000, 3_000_000]
    t = time.perf_counter()
    nb = neighbours(X)
    print(f"neighbours of {len(X)} vectors: {time.perf_counter() - t:.0f} s", flush=True)
    rows = []
    for n in sizes:
        V = grow(X, nb, n)
        truth = exact_top10(V, Q)
        print(f"{n}: vectors and exact top 10 ready", flush=True)
        path = DATA / "stores" / "scale"
        import shutil
        shutil.rmtree(path, ignore_errors=True)
        store = silt_memory.Store.create(str(path), MODEL, V.shape[1], strength_weight=0.0)
        t0 = time.perf_counter()
        ids = []
        for s in range(0, n, 50_000):  # a bulk load, then batches with a sleep after each, as a store grows
            ids += store.write_many([f"memory {k}" for k in range(s, min(s + 50_000, n))], V[s:s + 50_000].tolist())
            store.sleep()  # clusters split only here: without it they would grow far past split_at
            print(f"  {n}: loaded {min(s + 50_000, n)}, {store.cluster_count()} clusters, {time.perf_counter() - t0:.0f} s", flush=True)
        load = time.perf_counter() - t0
        row = {i: k for k, i in enumerate(ids)}
        r = {"memories": n, "clusters": store.cluster_count(), "load_seconds": round(load, 1), "by_probe": {}}
        for probe in (1, 12, 24, 48):
            for qi in range(len(Q)):  # warm the page cache
                store.recall("", Q[qi].tolist(), k=10, probe=probe, meaning_weight=1.0)
            times, found = [], 0
            for qi in range(len(Q)):
                t = time.perf_counter()
                hits = store.recall("", Q[qi].tolist(), k=10, probe=probe, meaning_weight=1.0)
                times.append(time.perf_counter() - t)
                found += len({row[h[0]] for h in hits} & truth[qi])
            times.sort()
            r["by_probe"][probe] = {"recall_at_10": round(found / (10 * len(Q)), 4), "typical_ms": round(times[len(times) // 2] * 1e3, 2), "slowest_1pct_ms": round(times[int(len(times) * 0.99)] * 1e3, 2)}
            print(n, probe, r["by_probe"][probe], flush=True)
        store.close()
        rows.append(r)
    return {"model": MODEL, "queries": len(Q), "sizes": rows}
