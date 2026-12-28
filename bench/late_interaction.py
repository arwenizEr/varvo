"""Late-interaction models (ColBERT and the like) with Varvo: SciFact nDCG@10.

Varvo keeps one vector per memory. A late-interaction model gives one vector per token, so it
joins as a reranker: Varvo's recall (bge-small, its default fusion) gives the top k, and the
model scores those by MaxSim, embedding their texts at query time (`fastembed_reranker`, what
`varvo-mcp --rerank` and `Memory(rerank=)` use). Against it: exact MaxSim over every document,
with the corpus's token vectors held in RAM.

    bench/.venv/bin/python bench/late_interaction.py [model]   # default answerdotai/answerai-colbert-small-v1
"""
import datetime
import json
import pathlib
import platform
import sys
import tempfile
import time

import numpy as np

import varvo
from domains import dataset, embedded, ndcg10 as ndcg
from varvo.mcp_server import fastembed_reranker

MODEL = sys.argv[1] if len(sys.argv) > 1 else "answerdotai/answerai-colbert-small-v1"


def main():
    corpus, queries, qrels = dataset("scifact")
    ids, texts = [c for c, _ in corpus], [t for _, t in corpus]
    E, QE = embedded("scifact", "BAAI/bge-small-en-v1.5", corpus, queries)
    qids = list(queries)
    store = varvo.Store.create(tempfile.mkdtemp() + "/s", "BAAI/bge-small-en-v1.5", E.shape[1])
    back = dict(zip(store.write_many(texts, E.tolist()), range(len(ids))))
    store.flush()
    store.sleep()
    hits = {qid: [back[h[0]] for h in store.recall(queries[qid], qe.tolist(), k=100)] for qid, qe in zip(qids, QE)}
    store.close()
    res = {"Varvo, bge-small (default)": float(np.mean([ndcg([ids[i] for i in hits[q][:10]], qrels[q]) for q in qids]))}
    rerank = fastembed_reranker(MODEL)
    for k in (30, 100):
        scores, t = [], time.perf_counter()
        for q in qids:
            cand = hits[q][:k]
            s = rerank(queries[q], [texts[i] for i in cand])
            scores.append(ndcg([ids[cand[j]] for j in np.argsort(s)[::-1][:10]], qrels[q]))
        res[f"Varvo, bge-small top {k}, reranked by MaxSim"] = float(np.mean(scores))
        res[f"rerank of {k}, seconds per query"] = round((time.perf_counter() - t) / len(qids), 3)
        print(res, flush=True)
    # exact MaxSim over every document: the corpus's token vectors once, in RAM
    from fastembed import LateInteractionTextEmbedding

    m = LateInteractionTextEmbedding(MODEL)
    docs = [d.astype(np.float16) for d in m.embed(texts, batch_size=32)]
    qs = list(m.query_embed([queries[q] for q in qids]))
    exact = [ndcg([ids[i] for i in np.argsort([-float((q @ d.astype(np.float32).T).max(1).sum()) for d in docs])[:10]], qrels[qid]) for q, qid in zip(qs, qids)]
    res["exact MaxSim over every document"] = float(np.mean(exact))
    print(res)
    out = {"machine": {"chip": platform.processor() or platform.machine(), "macos": platform.mac_ver()[0]}, "date": datetime.date.today().isoformat(),
           "model": MODEL, "dataset": "scifact", "docs": len(ids), "queries": len(qids), "ndcg@10": res}
    path = pathlib.Path(__file__).parent / "results" / f"late_interaction_{out['date']}.json"
    json.dump(out, open(path, "w"), indent=1)
    print("wrote", path)


if __name__ == "__main__":
    main()
