"""Bytes per memory on disk, by file and by cache section, with write and recall times and nDCG@10 (SciFact).

    bench/.venv/bin/python bench/terms_bytes.py [label]   # appends to bench/results/terms_bytes_<date>.json
"""
import collections, datetime, glob, json, os, pathlib, platform, re, struct, sys, tempfile, time

import numpy as np

import varvo
from domains import dataset, embedded, ndcg10 as ndcg


def main():
    corpus, queries, qrels = dataset("scifact")
    ids, texts = [c for c, _ in corpus], [t for _, t in corpus]
    E, QE = embedded("scifact", "BAAI/bge-small-en-v1.5", corpus, queries)
    root = tempfile.mkdtemp() + "/s"
    s = varvo.Store.create(root, "BAAI/bge-small-en-v1.5", E.shape[1])
    emb = E.tolist()
    w = time.perf_counter()
    back = dict(zip(s.write_many(texts, emb), range(len(ids))))
    s.flush()
    write_us = 1e6 * (time.perf_counter() - w) / len(ids)
    s.sleep(); s.close()
    n = len(texts)
    files = collections.Counter()
    for d, _, fs in os.walk(root):
        for f in fs:
            files[re.sub(r"\d+", "N", f)] += os.path.getsize(os.path.join(d, f))
    sections = [0, 0, 0]
    for f in glob.glob(root + "/clusters/*/cache.vv"):
        h = open(f, "rb").read(104)
        for i in range(3):
            sections[i] += struct.unpack_from("<Q", h, 56 + 16 * i)[0]
    s = varvo.Store.open(root)
    qids = list(queries)
    for _ in range(2):  # warm the page cache
        hits = {q: [back[h[0]] for h in s.recall(queries[q], qe.tolist(), k=10)] for q, qe in zip(qids, QE)}
    t, times = time.perf_counter(), []
    for q, qe in zip(qids, QE):
        a = time.perf_counter(); s.recall(queries[q], qe.tolist(), k=10); times.append(time.perf_counter() - a)
    s.close()
    out = {"label": sys.argv[1] if len(sys.argv) > 1 else "", "docs": n, "text_bytes_per_doc": round(sum(len(x.encode()) for x in texts) / n),
           "bytes_per_doc": {k: round(v / n) for k, v in files.most_common() if v / n >= 1}, "total_per_doc": round(sum(files.values()) / n),
           "cache_sections_per_doc": dict(zip(["index", "vectors", "terms"], [round(x / n) for x in sections])),
           "recall_ms_median": round(1000 * float(np.median(times)), 3), "recall_ms_p95": round(1000 * float(np.percentile(times, 95)), 3),
           "write_us_per_memory": round(write_us, 1), "ndcg@10": round(float(np.mean([ndcg([ids[i] for i in hits[q]], qrels[q]) for q in qids])), 4)}
    print(json.dumps(out))
    path = pathlib.Path(__file__).parent / "results" / f"terms_bytes_{datetime.date.today().isoformat()}.json"
    runs = json.load(open(path))["runs"] if path.exists() else []
    json.dump({"machine": {"chip": platform.processor() or platform.machine(), "macos": platform.mac_ver()[0]}, "dataset": "scifact", "runs": runs + [out]}, open(path, "w"), indent=1)


if __name__ == "__main__":
    main()
