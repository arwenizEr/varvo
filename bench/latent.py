"""Latent vectors, the idea of multi-head latent attention applied to Varvo's vectors section
(THEORY, "Latent vectors"): project each embedding onto the top k principal directions of the
store's own embeddings, scan with those, and rescore the best R candidates with the full vectors
every record already holds. Does recall survive, and how much smaller is the scan?

    python3 bench/run.py latent
"""
import json

import numpy as np

from retrieval import QUERY_PREFIX, embed


def int8(X):
    """Varvo's int8 encoding: per-vector scale, values rounded to [-127, 127]."""
    s = np.abs(X).max(axis=1, keepdims=True) / 127 + 1e-12
    return np.round(X / s).astype(np.int8), s


def latent(store="200000", dims="48,64,96,128,192", rerank="0,20,50,100", seed="0"):
    from lme_m import OUT

    rng = np.random.default_rng(int(seed))
    emb = np.load(OUT / "embeddings.npy", mmap_mode="r")
    idx = np.sort(rng.choice(len(emb), int(store), replace=False))
    X = np.asarray(emb[idx], dtype=np.float32)
    qs = [json.loads(l)["question"] for l in open(OUT / "questions.jsonl")]
    Q = embed(qs, QUERY_PREFIX)
    exact = np.argsort(-(Q @ X.T), axis=1)[:, :10]  # the true top 10, full precision
    Xq, s = int8(X)
    full8 = np.argsort(-(Q @ (Xq * s).T), axis=1)[:, :10]
    hit = lambda got: float(np.mean([len(set(a) & set(b)) / 10 for a, b in zip(got, exact)]))
    out = {"store": len(X), "queries": len(Q), "int8, 384 dims (today)": round(hit(full8), 4), "latent": {}}
    print("int8 384 (today):", out["int8, 384 dims (today)"], flush=True)
    mu = X.mean(axis=0)
    _, _, Vt = np.linalg.svd(X[rng.choice(len(X), min(50000, len(X)), replace=False)] - mu, full_matrices=False)
    for k in [int(d) for d in dims.split(",")]:
        P = Vt[:k].T  # 384 x k, learned from the store's own vectors
        Lq, ls = int8((X - mu) @ P)
        approx = (Q @ P) @ (Lq * ls).T + (Q @ mu)[:, None]  # q·x ≈ q·μ + (Pᵀq)·(Pᵀ(x−μ))
        row = {"bytes_per_vector": k, "share_of_today": round(k / 384, 3)}
        for R in [int(r) for r in rerank.split(",")]:
            if R == 0:
                got = np.argsort(-approx, axis=1)[:, :10]
            else:
                cand = np.argsort(-approx, axis=1)[:, :R]
                full = np.einsum("qd,qrd->qr", Q, (Xq[cand] * s[cand]))  # the records' own int8 vectors
                got = np.take_along_axis(cand, np.argsort(-full, axis=1)[:, :10], axis=1)
            row[f"recall@10, rescoring {R}" if R else "recall@10, latent only"] = round(hit(got), 4)
        out["latent"][k] = row
        print(k, row, flush=True)
    return out
