"""ForgetEval (deeplethe/lethe): does a memory let go when told? Five families (supersession, decay,
amnesia, purge, drift) of generated cases, and ForgetEval-Adv's 385 adversarial ones (substring
traps, prefix collisions, paraphrases, negation, identifiers written differently...). Each case writes
facts among distractors, applies its changes ("supersede", "release", "purge" by a query), then
passes when recall's top 10 holds every must-contain string and no must-not-contain one. No model.

Both systems here use the same embedder (bge-small) and the same rules for turning a query into
deletions, LangGraph's adapter in ForgetEval (no model): supersede deletes the best match and writes
the new fact; release deletes every hit of the top 20 above the widest gap in similarity; purge
deletes the best match and any hit with the same text. So the difference is the store:
  varvo  - Varvo recall (meaning and exact words fused); purge ranks by exact words only
  vector - exact cosine over the same embeddings
Published (all-MiniLM-L6-v2, ForgetEval's README): LangGraph 99.5% template, 62.9% adversarial.

    python3 bench/run.py forgeteval 200
"""
import pathlib
import sys
import unicodedata
import urllib.request

import numpy as np

from retrieval import DATA, QUERY_PREFIX, embed, fresh_store

COMMIT = "b6053b7bdacc78a91b9ea4bb25f32edad278c495"
FILES = ["generate.py", "adversarial.py", "adversarial_generated.py"]
HOME = DATA / "forgeteval"


def cases(n_per_family):
    """ForgetEval's own case code (data and templates only: it imports `random` and `dataclasses`),
    fetched once at a fixed commit."""
    pkg = HOME / "bench" / "forgeteval"
    pkg.mkdir(parents=True, exist_ok=True)
    for f in ["__init__.py"]:
        (pkg / f).touch()
        (pkg.parent / f).touch()
    for f in FILES:
        if not (pkg / f).exists():
            url = f"https://raw.githubusercontent.com/deeplethe/lethe/{COMMIT}/bench/forgeteval/{f}"
            (pkg / f).write_bytes(urllib.request.urlopen(url, timeout=60).read())
    sys.path.insert(0, str(HOME))
    try:
        from bench.forgeteval.adversarial import ADVERSARIAL_TESTS, case_to_attack_category
        from bench.forgeteval.generate import generate
    finally:
        sys.path.remove(str(HOME))
    return generate(n_per_family, seed=42, distractors=4), ADVERSARIAL_TESTS, case_to_attack_category


def gap(sims, min_gap=0.05):
    """ForgetEval's release threshold: the middle of the widest gap in descending similarities, or 95%
    of the best when no gap is at least `min_gap`."""
    s = sorted(sims, reverse=True)
    if len(s) < 2:
        return s[0] * 0.95 if s else float("inf")
    g, i = max((s[i] - s[i + 1], i) for i in range(len(s) - 1))
    return (s[i] + s[i + 1]) / 2 if g >= min_gap else s[0] * 0.95


def norm(t):
    return " ".join(unicodedata.normalize("NFKC", t).lower().split())


class Vector:
    """Exact cosine search over a list."""

    def reset(self):
        self.texts, self.vecs = [], []

    def inscribe_many(self, texts):
        self.texts += texts
        self.vecs += list(embed(texts))

    def hits(self, query, k, exact=False):  # (key, text, similarity), best first
        live = [i for i, t in enumerate(self.texts) if t is not None]
        if not live:
            return []
        q = embed([query], QUERY_PREFIX)[0]
        sims = np.stack([self.vecs[i] for i in live]) @ q
        return [(live[j], self.texts[live[j]], float(sims[j])) for j in np.argsort(-sims)[:k]]

    def delete(self, key):
        self.texts[key] = None


class Varvo:
    def __init__(self):
        self.store, self.n = None, 0

    def reset(self):
        if self.store:
            self.store.close()
        self.n += 1
        self.store = fresh_store(f"forgeteval-{self.n % 2}")

    def inscribe_many(self, texts):
        self.store.write_many(texts, embed(texts).tolist())

    def hits(self, query, k, exact=False):
        q = embed([query], QUERY_PREFIX)[0].tolist()
        return [(h[0], h[1], h[3]) for h in self.store.recall(query, q, k, None, 0.0 if exact else None)]

    def delete(self, key):
        self.store.delete(key)


class Adapter:
    """ForgetEval's interface over a store, with LangGraph's rules."""

    def __init__(self, store):
        self.s = store
        self.pending = []

    def reset(self):
        self.s.reset()
        self.pending = []

    def inscribe(self, text):
        self.pending.append(text)  # a case writes all its facts before any change: one batch

    def _flush(self):
        if self.pending:
            self.s.inscribe_many(self.pending)
            self.pending = []

    def recall_texts(self, query, k=5):
        self._flush()
        return [t for _, t, _ in self.s.hits(query, k)]

    def supersede(self, old_query, new_text):
        self._flush()
        top = self.s.hits(old_query, 1)
        if top:
            self.s.delete(top[0][0])
        self.s.inscribe_many([new_text])

    def release(self, query):
        self._flush()
        hits = self.s.hits(query, 20)
        thr = gap([h[2] for h in hits])
        gone = [h for h in hits if h[2] >= thr]
        for h in gone:
            self.s.delete(h[0])
        return len(gone)

    def purge(self, query):
        self._flush()
        hits = self.s.hits(query, 20, exact=True)
        if not hits:
            return 0
        gone = [h for h in hits if norm(h[1]) == norm(hits[0][1])]
        for h in gone:
            self.s.delete(h[0])
        return len(gone)


def score(adapter, suite, group):
    out = {}
    for c in suite:
        adapter.reset()
        try:
            ok = c.run(adapter)
        except Exception as e:  # a case the adapter can't run fails, as in ForgetEval
            print(c.id, type(e).__name__, e, flush=True)
            ok = False
        out.setdefault(group(c), []).append(ok)
    total = [x for v in out.values() for x in v]
    return {"overall": round(sum(total) / len(total), 4), "passed": sum(total), "cases": len(total), **{g: round(sum(v) / len(v), 4) for g, v in sorted(out.items())}}


def forgeteval(n_per_family="200"):
    template, adversarial, category = cases(int(n_per_family))
    report = {"commit": COMMIT, "embedder": "BAAI/bge-small-en-v1.5", "template_cases_per_family": int(n_per_family)}
    for name, store in (("varvo", Varvo()), ("vector", Vector())):
        a = Adapter(store)
        report[name] = {
            "template": score(a, template, lambda c: c.family),
            "adversarial": score(a, adversarial, lambda c: category(c.id)),
        }
        print(name, report[name], flush=True)
        if isinstance(store, Varvo) and store.store:
            store.store.close()
    return report


if __name__ == "__main__":  # a self-check of the release threshold, no model
    assert gap([0.9, 0.88, 0.5, 0.48]) == (0.88 + 0.5) / 2
    assert gap([0.9, 0.88, 0.87]) == 0.9 * 0.95 and gap([]) == float("inf")
    print("ok")
