"""4-bit vectors files on a real store (SPEC "Vectors", encoding 3): the 221k-sentence store of
`bench/run.py encryption`, its 500 queries and their exact top 10. Recall at 8 bits, then at 4 bits
with rescores of 50 and 20 (the caches rebuilt each time), then back to 8: how much of the exact top
10 each finds, warm recall time, and the vectors files' bytes.

    python3 bench/run.py int4
"""
import pathlib
import shutil
import struct
import time

import silt_memory
from encryption import DATA, setup

PATH = DATA / "stores" / "encryption-plain"


def vectors_bytes(path):
    total = 0
    for p in pathlib.Path(path, "clusters").glob("*/cache.silt"):
        total += struct.unpack_from("<Q", open(p, "rb").read(80), 72)[0]  # the vectors section's length
    return total


def rebuild(bits, rescore=50):
    silt_memory.Store.set_setting(str(PATH), "recall.vector_bits", str(bits))
    silt_memory.Store.set_setting(str(PATH), "recall.rescore", str(rescore))
    for p in pathlib.Path(PATH, "clusters").glob("*/cache.silt"):
        p.unlink()
    silt_memory.Store.open(str(PATH)).close()  # the caches are written again at this close


def measure(texts, queries, qemb, exact, probe=12):
    index = {t: i for i, t in enumerate(texts)}
    s = silt_memory.Store.open(str(PATH))
    out = {}
    for mode, cue in (("meaning", lambda qi: ""), ("fused", lambda qi: queries[qi])):
        w = 1.0 if mode == "meaning" else None
        for qi in range(len(queries)):  # warm the page cache
            s.recall(cue(qi), qemb[qi].tolist(), k=10, probe=probe, meaning_weight=w)
        times, found, tops = [], 0, []
        for qi in range(len(queries)):
            t = time.perf_counter()
            h = s.recall(cue(qi), qemb[qi].tolist(), k=10, probe=probe, meaning_weight=w)
            times.append(time.perf_counter() - t)
            found += len({index.get(x[1], -1) for x in h} & set(exact[qi].tolist()))
            tops.append([x[0] for x in h])
        times.sort()
        out[mode] = {"recall_at_10": round(found / (10 * len(queries)), 4), "typical_ms": round(times[len(times) // 2] * 1e3, 2), "slowest_1pct_ms": round(times[int(len(times) * 0.99)] * 1e3, 2), "tops": tops}
    s.close()
    return out


def int4():
    texts, emb, _, queries, qemb, exact = setup()
    if not (PATH / "MANIFEST").exists():
        raise SystemExit("run bench/run.py encryption first: it builds the 221k store")
    report = {"memories": len(texts), "queries": len(queries), "runs": {}}
    runs = [("8 bits", 8, 50), ("4 bits, rescore 50", 4, 50), ("4 bits, rescore 20", 4, 20)]
    base = None
    for name, bits, rescore in runs:
        rebuild(bits, rescore)
        r = measure(texts, queries, qemb, exact)
        r["vectors_mb"] = round(vectors_bytes(PATH) / 1e6, 1)
        if base is None:
            base = r
        for mode in ("meaning", "fused"):
            same = sum(len(set(a) & set(b)) for a, b in zip(r[mode]["tops"], base[mode]["tops"]))
            r[mode]["same_as_8_bits"] = round(same / sum(len(a) for a in base[mode]["tops"]), 4)
        report["runs"][name] = {k: ({m: {x: y for x, y in v.items() if x != "tops"} for m, v in [(k, v)]}[k] if isinstance(v, dict) else v) for k, v in r.items()}
        print(name, report["runs"][name], flush=True)
    rebuild(8)  # the store as it was
    return report
