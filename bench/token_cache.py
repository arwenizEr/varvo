"""The token-vector cache: a late-interaction reranker's time per recall before and after its
cache holds the candidates' token vectors. SciFact, Varvo's bge-small recall, top 30 reranked by
MaxSim with answerdotai/answerai-colbert-small-v1 (fastembed, CPU), through `Store.search`.

    bench/.venv/bin/python bench/token_cache.py
"""
import datetime
import json
import os
import pathlib
import platform
import shutil
import tempfile
import time

import numpy as np

import varvo
from domains import dataset, embedded, ndcg10 as ndcg
from varvo.mcp_server import fastembed_reranker

MODEL = "answerdotai/answerai-colbert-small-v1"


def main():
    corpus, queries, qrels = dataset("scifact")
    ids, texts = [c for c, _ in corpus], [t for _, t in corpus]
    E, QE = embedded("scifact", "BAAI/bge-small-en-v1.5", corpus, queries)
    qids = list(queries)
    path = tempfile.mkdtemp() + "/s"
    store = varvo.Store.create(path, "BAAI/bge-small-en-v1.5", E.shape[1])
    back = dict(zip(store.write_many(texts, E.tolist()), range(len(ids))))
    store.close()
    # a benchmark store on a nearly full disk: the floor is tested in Rust, not here
    for k in ("tokens.free_floor_percent", "tokens.free_floor_mb"):
        varvo.Store.set_setting(path, k, "0")
    store = varvo.Store.open(path)
    store.sleep()
    rerank = fastembed_reranker(MODEL)
    rerank.store = store
    res = {}
    for name in ("first recall (embeds and keeps)", "second recall (from the cache)"):
        scores, t = [], time.perf_counter()
        for q, qe in zip(qids, QE):
            hits = store.search(queries[q], qe.tolist(), k=10, rerank=rerank, rerank_depth=30)
            scores.append(ndcg([ids[back[h["id"]]] for h in hits], qrels[q]))
        res[name] = {"ndcg@10": round(float(np.mean(scores)), 4), "seconds per recall": round((time.perf_counter() - t) / len(qids), 4)}
        print(name, res[name], flush=True)
    store.close()
    held = sum(f.stat().st_size for f in pathlib.Path(path, "tokens").iterdir())
    store = varvo.Store.open(path)
    rerank.store = store
    t = time.perf_counter()
    for q, qe in zip(qids, QE):
        store.search(queries[q], qe.tolist(), k=10, rerank=rerank, rerank_depth=30)
    res["after a reopen (from disk)"] = {"seconds per recall": round((time.perf_counter() - t) / len(qids), 4)}
    print(res["after a reopen (from disk)"], flush=True)
    store.close()
    shutil.rmtree(os.path.dirname(path))
    out = {"machine": {"chip": platform.processor() or platform.machine(), "macos": platform.mac_ver()[0]}, "date": datetime.date.today().isoformat(),
           "model": MODEL, "dataset": "scifact", "docs": len(ids), "queries": len(qids), "cache_bytes": held, "cache_bytes_per_doc": round(held / len(ids)), "results": res}
    p = pathlib.Path(__file__).parent / "results" / f"token_cache_{out['date']}.json"
    json.dump(out, open(p, "w"), indent=1)
    print("wrote", p)


if __name__ == "__main__":
    main()
