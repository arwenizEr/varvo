"""4-bit vectors files on BEIR (FiQA, SciFact, NFCorpus): nDCG@10 and recall@100 of Silt's recall
at 8 bits and at 4 bits, on one store per dataset with its caches rebuilt for each setting, so the
rotation and the clusters are the same. A second data set for SPEC "Vectors", encoding 3.

    python3 bench/run.py int4_domains
"""
import pathlib
import shutil
import time

import numpy as np
import silt_memory

from domains import OUT, dataset, embedded, ndcg10, recall100

MODEL = "BAAI/bge-small-en-v1.5"


def caches(path, bits):
    silt_memory.Store.set_setting(str(path), "recall.vector_bits", str(bits))
    for p in pathlib.Path(path, "clusters").glob("*/cache.silt"):
        p.unlink()
    silt_memory.Store.open(str(path)).close()


def one(name):
    corpus, queries, qrels = dataset(name)
    E, Q = embedded(name, MODEL, corpus, queries)
    ids, qids = [c for c, _ in corpus], list(queries)
    path = OUT / "store-int4"
    shutil.rmtree(path, ignore_errors=True)
    s = silt_memory.Store.create(str(path), MODEL, E.shape[1], strength_weight=0.0)
    sid = s.write_many([t for _, t in corpus], E.tolist())
    s.close()
    row = {i: n for n, i in enumerate(sid)}
    out = {"dataset": name, "documents": len(corpus), "queries": len(qids)}
    for bits in (8, 4):
        caches(path, bits)
        s = silt_memory.Store.open(str(path))
        res = {"meaning": [], "fused": []}
        times = []
        for qi, qid in enumerate(qids):
            t = time.perf_counter()
            m = [ids[row[h[0]]] for h in s.recall(queries[qid], Q[qi].tolist(), k=100, meaning_weight=1.0)]
            times.append(time.perf_counter() - t)
            f = [ids[row[h[0]]] for h in s.recall(queries[qid], Q[qi].tolist(), k=100)]
            res["meaning"].append((ndcg10(m, qrels[qid]), recall100(m, qrels[qid])))
            res["fused"].append((ndcg10(f, qrels[qid]), recall100(f, qrels[qid])))
        s.close()
        vb = sum(__import__("struct").unpack_from("<Q", open(p, "rb").read(80), 72)[0] for p in pathlib.Path(path, "clusters").glob("*/cache.silt"))
        out[f"{bits} bits"] = {k: {"ndcg@10": round(float(np.mean([a for a, _ in v])), 4), "recall@100": round(float(np.mean([b for _, b in v])), 4)} for k, v in res.items()}
        out[f"{bits} bits"]["vectors_mb"] = round(vb / 1e6, 2)
        out[f"{bits} bits"]["typical_ms"] = round(sorted(times)[len(times) // 2] * 1e3, 2)
        print(name, bits, out[f"{bits} bits"], flush=True)
    shutil.rmtree(path)
    return out


def int4_domains(*names):
    return {n: one(n) for n in (names or ("scifact", "nfcorpus", "fiqa"))}
