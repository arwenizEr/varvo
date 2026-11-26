"""What encryption at rest costs: the same 221k real sentences in a plain store and an encrypted
one (passphrase, Argon2id at the default cost). Load time, disk, open time, and warm recall time
and recall@10 against the exact top 10, meaning only, at 12 and 24 clusters. Each store has its own
rotation seed, so their int8 vectors and hits differ a little; recall@10 says whether that matters.
"""
import os
import shutil
import time

import numpy as np
import silt_memory
from retrieval import DATA, MODEL, setup

PASSPHRASE = "benchmark passphrase"


def disk(path):
    return sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(path) for f in fs)


def encryption():
    """bench/run.py encryption: plain against encrypted, the same 221k sentences and 500 queries."""
    texts, emb, _, queries, qemb, exact = setup()
    n = len(texts)
    key = {"passphrase": PASSPHRASE}
    out = {"model": MODEL, "memories": n, "queries": len(queries), "stores": {}}
    for name, k in (("plain", {}), ("encrypted", key)):
        path = DATA / "stores" / f"encryption-{name}"
        shutil.rmtree(path, ignore_errors=True)
        t0 = time.perf_counter()
        store = silt_memory.Store.create(str(path), MODEL, emb.shape[1], strength_weight=0.0, **k)
        index = {}
        for s in range(0, n, 50_000):
            ids = store.write_many(texts[s:min(s + 50_000, n)], emb[s:min(s + 50_000, n)].tolist())
            index.update({i: s + k for k, i in enumerate(ids)})
            store.sleep()
        store.close()
        r = {"load_seconds": round(time.perf_counter() - t0, 1), "disk_mb": round(disk(path) / 1e6, 1)}
        opens = []
        for _ in range(5):
            t = time.perf_counter()
            store = silt_memory.Store.open(str(path), **k)
            opens.append(time.perf_counter() - t)
            store.close()
        r["open_ms"] = round(sorted(opens)[2] * 1e3, 1)
        store = silt_memory.Store.open(str(path), **k)
        r["by_probe"] = {}
        for probe in (12, 24):
            for qi in range(len(queries)):  # warm the page cache
                store.recall("", qemb[qi].tolist(), k=10, probe=probe, meaning_weight=1.0)
            times, found = [], 0
            for qi in range(len(queries)):
                t = time.perf_counter()
                h = store.recall("", qemb[qi].tolist(), k=10, probe=probe, meaning_weight=1.0)
                times.append(time.perf_counter() - t)
                found += len({index[x[0]] for x in h} & set(exact[qi].tolist()))
            times.sort()
            r["by_probe"][probe] = {"recall_at_10": round(found / (10 * len(queries)), 4), "typical_ms": round(times[len(times) // 2] * 1e3, 2), "slowest_1pct_ms": round(times[int(len(times) * 0.99)] * 1e3, 2)}
            print(name, probe, r["by_probe"][probe], flush=True)
        store.close()
        out["stores"][name] = r
        print(name, r, flush=True)
    return out
