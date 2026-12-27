"""varvo.media.multivector: one vector per set of vectors, as late-interaction models give, found
by a Varvo store about as the sets' own Chamfer (MaxSim) similarity ranks them; and
varvo.media.generated: a generative model's output made once.

    bench/.venv/bin/python bench/tests/test_multivector.py
"""
import os
import tempfile

import numpy as np

import varvo
from varvo.media import generated, multivector

DIM, DOCS, TOKENS = 64, 400, 24


def chamfer(q, d):
    return float((q @ d.T).max(axis=1).sum())


def sets(rng):
    """Documents of TOKENS unit vectors, each drawn from a few of 50 shared themes; a query is a
    few of one document's vectors, blurred."""
    themes = rng.standard_normal((50, DIM))
    docs = []
    for _ in range(DOCS):
        mine = themes[rng.choice(50, 4, replace=False)]
        v = mine[rng.integers(0, 4, TOKENS)] + 0.6 * rng.standard_normal((TOKENS, DIM))
        docs.append(v / np.linalg.norm(v, axis=1, keepdims=True))
    return docs


def ranking():
    rng = np.random.default_rng(7)
    docs = sets(rng)
    doc, query = multivector(DIM, seed=1)
    store = varvo.Store.create(tempfile.mkdtemp() + "/s", "test-fde", 20 * 8 * DIM)
    ids = [store.write(f"doc {i}", doc(d)) for i, d in enumerate(docs)]
    store.flush()
    pooled = np.stack([d.mean(0) / np.linalg.norm(d.mean(0)) for d in docs])
    found = fde_top1 = mean_top1 = 0
    for i in rng.choice(DOCS, 100, replace=False):
        q = docs[i][rng.choice(TOKENS, 6, replace=False)] + 0.3 * rng.standard_normal((6, DIM))
        q /= np.linalg.norm(q, axis=1, keepdims=True)
        best = int(np.argmax([chamfer(q, d) for d in docs]))  # the exact late-interaction answer
        hits = [h[0] for h in store.recall("", query(q), k=10, meaning_weight=1.0)]
        found += ids[best] in hits
        fde_top1 += hits[0] == ids[best]
        mean_top1 += int(np.argmax(pooled @ q.mean(0))) == best
    store.close()
    # through the store's cosine and int8 vectors, the exact answer is in the top 10 nearly always
    assert found >= 90, found
    assert fde_top1 >= mean_top1, (fde_top1, mean_top1)  # no worse than averaging the vectors
    print(f"ok: exact MaxSim answer in the top 10 {found}/100, first {fde_top1}/100 (mean pooling first {mean_top1}/100)")


def stable():
    """The same arguments give the same vectors: a store's vectors stay comparable across runs."""
    x = np.random.default_rng(3).standard_normal((5, DIM))
    assert multivector(DIM, seed=4)[0](x) == multivector(DIM, seed=4)[0](x)
    assert multivector(DIM, seed=4)[0](x) != multivector(DIM, seed=5)[0](x)
    assert len(multivector(DIM, reps=2, bits=3, proj=None)[1](x)) == 2 * 8 * DIM
    print("ok: stable")


def made_once():
    words = lambda t: [float(t.count(c)) for c in "aeiourstln"] + [0.1]
    memory = varvo.Memory(tempfile.mkdtemp() + "/s", words, words, model="stand-in")
    folder = tempfile.mkdtemp()
    calls = []

    def run():
        calls.append(1)
        path = os.path.join(folder, f"cat{len(calls)}.png")
        open(path, "wb").close()
        return path

    first = generated(memory, "sd-turbo", "a cat on a red sofa", run, steps=4)
    again = generated(memory, "sd-turbo", "a cat on a red sofa", run, steps=4)
    assert first["made"] and not again["made"] and again["path"] == first["path"] and len(calls) == 1
    assert generated(memory, "sd-turbo", "a cat on a red sofa", run, steps=8)["made"], "other settings, another output"
    os.remove(first["path"])
    assert generated(memory, "sd-turbo", "a cat on a red sofa", run, steps=4)["made"], "made again when the file is gone"
    hit = memory.recall("cat sofa", k=1, kinds=["image"])[0]
    assert hit["media"]["type"] == "image/png" and "made by sd-turbo" in hit["text"], hit
    memory.close()
    print("ok: made once")


if __name__ == "__main__":
    ranking()
    stable()
    made_once()
