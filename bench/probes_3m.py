"""Recall@10 at more probes on the 3M scale store (bench/data/stores/scale, left by `bench/run.py scale
3000000`), to settle THEORY's Conjecture 2 for Silt: bench/.venv/bin/python bench/probes_3m.py out.json
(run from bench/)."""
import json, sys, time
import numpy as np, silt_memory
sys.path.insert(0, ".")
import scale
from retrieval import DATA, setup
_, emb, _, _, qemb, _ = setup()
X, Q = emb.astype(np.float32), qemb.astype(np.float32)
nb = scale.neighbours(X)
V = scale.grow(X, nb, 3_000_000)
truth = scale.exact_top10(V, Q)
del V
s = silt_memory.Store.open(str(DATA / "stores" / "scale"))
out = {}
for probe in (24, 48, 64, 96, 128):
    for qi in range(len(Q)):
        s.recall("", Q[qi].tolist(), k=10, probe=probe, meaning_weight=1.0)
    found, times = 0, []
    for qi in range(len(Q)):
        t = time.perf_counter()
        hits = s.recall("", Q[qi].tolist(), k=10, probe=probe, meaning_weight=1.0)
        times.append(time.perf_counter() - t)
        found += len({int(h[1].split()[1]) for h in hits} & truth[qi])
    times.sort()
    out[probe] = {"recall_at_10": round(found / (10 * len(Q)), 4), "typical_ms": round(times[len(times) // 2] * 1e3, 2)}
    print(probe, out[probe], flush=True)
s.close()
json.dump(out, open(sys.argv[1], "w"), indent=1)
