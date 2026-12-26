"""Retrieval benchmarks: recall@10 vs exact search on real sentences, and LoCoMo evidence retrieval.

Data and embeddings are cached in bench/data/ (not committed).
"""

import atexit
import json
import os
import pathlib
import shutil
import subprocess
import threading
import time
import urllib.request

import numpy as np

import varvo

DATA = pathlib.Path(__file__).resolve().parent / "data"
MODEL = "BAAI/bge-small-en-v1.5"
# bge v1.5 asks for this prefix on short queries that search for passages
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
LOCOMO_URL = "https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json"

_model = None


def embed(texts, prefix=""):
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer

        _model = SentenceTransformer(MODEL, device="mps")
    return _model.encode([prefix + t for t in texts], batch_size=256, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False).astype(np.float32)


def release_embedder(free=60, wait=120):
    """Drops the embedder and its GPU memory before a reader model loads, then waits (at most `wait`
    seconds) for macOS to count `free`% of memory free again: it lags the release by some seconds."""
    import gc
    import subprocess
    import time

    import torch

    global _model
    _model = None
    gc.collect()
    torch.mps.empty_cache()
    for _ in range(wait // 5):
        r = subprocess.run(["sysctl", "-n", "kern.memorystatus_level"], capture_output=True, text=True)
        if not r.stdout.strip().isdigit() or int(r.stdout) >= free:
            return
        time.sleep(5)


def cached(name, make):
    path = DATA / name
    if not path.exists():
        DATA.mkdir(exist_ok=True)
        value = make()
        np.save(path, value) if name.endswith(".npy") else path.write_text(json.dumps(value))
    return np.load(path) if name.endswith(".npy") else json.loads(path.read_text())


def sentences():
    import nltk

    nltk.data.path.insert(0, str(DATA / "nltk"))
    for c in ["brown", "gutenberg", "webtext", "reuters", "punkt", "punkt_tab"]:
        nltk.download(c, download_dir=str(DATA / "nltk"), quiet=True)
    from nltk.corpus import brown, gutenberg, reuters, webtext

    seen, out = set(), []
    for corpus in (brown, gutenberg, webtext, reuters):
        for s in corpus.sents():
            text = " ".join(s)
            if len(s) >= 4 and text not in seen:
                seen.add(text)
                out.append(text)
    return out


def fresh_store(name, **kw):
    path = DATA / "stores" / name
    shutil.rmtree(path, ignore_errors=True)
    atexit.register(shutil.rmtree, path, ignore_errors=True)  # built again by every run
    path.parent.mkdir(parents=True, exist_ok=True)
    # these benchmarks measure the index and keyword fusion, so strength stays out of the ranking;
    # one rotation seed, so two runs over the same embeddings recall alike (SPEC #186)
    return varvo.Store.create(str(path), MODEL, 384, **{"strength_weight": 0.0, "rotation_seed": 1, **kw})


def ms(xs):
    xs = sorted(xs)
    return {"typical_ms": round(xs[len(xs) // 2] * 1e3, 2), "slowest_1pct_ms": round(xs[int(len(xs) * 0.99)] * 1e3, 2)}


def setup():
    """The 221k sentences, 500 half-sentence queries, and their exact top 10."""
    texts = cached("sentences.json", sentences)
    emb = cached("sentences_bge-small.npy", lambda: embed(texts))
    rng = np.random.default_rng(0)
    picks = rng.choice(len(texts), 500, replace=False)

    def half(i):
        words = texts[i].split()
        keep = sorted(rng.choice(len(words), max(1, len(words) // 2), replace=False))
        return " ".join(words[j] for j in keep)

    queries = cached("queries.json", lambda: [half(int(i)) for i in picks])
    qemb = cached("queries_bge-small.npy", lambda: embed(queries))  # cached: later runs need no GPU
    exact = np.argsort(-(qemb @ emb.T), axis=1)[:, :10]
    return texts, emb, picks, queries, qemb, exact


def recall_at_10(store, index, qemb, exact, probe):
    found = 0
    for qi in range(len(qemb)):
        hits = store.recall("", qemb[qi].tolist(), k=10, probe=probe, meaning_weight=1.0)
        found += len({index[h[0]] for h in hits if h[0] in index} & set(exact[qi].tolist()))
    return round(found / (10 * len(qemb)), 4)


def grow(batch="2000"):
    """A store grown from empty by splitting alone vs one built by k-means: recall@10 on the same queries."""
    texts, emb, picks, queries, qemb, exact = setup()
    batch = int(batch)
    kmeans = fresh_store("grow-kmeans")
    kindex = {id_: i for i, id_ in enumerate(kmeans.write_many(texts, emb.tolist()))}
    kmeans.flush()
    split = fresh_store("grow-split")
    sindex, sleeps, t = {}, 0, time.perf_counter()
    for start in range(0, len(texts), batch):
        for i in range(start, min(start + batch, len(texts))):
            sindex[split.write(texts[i], emb[i].tolist())] = i
        split.flush()
        split.sleep()  # an idle moment between bursts of work: clusters split as they fill
        sleeps += 1
    grow_s = time.perf_counter() - t
    result = {"model": MODEL, "memories": len(texts), "batch": batch, "sleeps": sleeps, "grow_seconds": round(grow_s, 1),
              "kmeans_clusters": kmeans.cluster_count(), "split_clusters": split.cluster_count(), "recall_at_10": {}}
    for probe in [12, 24, 32]:
        k, s = recall_at_10(kmeans, kindex, qemb, exact, probe), recall_at_10(split, sindex, qemb, exact, probe)
        result["recall_at_10"][probe] = {"kmeans": k, "split_on_arrival": s, "points_behind": round(100 * (k - s), 1)}
        print(probe, result["recall_at_10"][probe], flush=True)
    kmeans.close()
    split.close()
    return result


def keep_sudo():
    """Asks for the password once, then keeps sudo's permission alive (it lasts about 5 minutes)."""
    subprocess.run(["sudo", "-v"], check=True)

    def refresh():
        while True:
            time.sleep(60)
            subprocess.run(["sudo", "-n", "-v"])

    threading.Thread(target=refresh, daemon=True).start()


class Image:
    """A disk image the store lives on: unmounting it drops its files from the page cache, which
    `purge` does for the whole machine but only with sudo."""

    def __init__(self):
        import tempfile
        self.dir = tempfile.mkdtemp()
        self.file, self.mnt = self.dir + "/cold.sparseimage", self.dir + "/mnt"
        subprocess.run(["hdiutil", "create", "-size", "8g", "-fs", "APFS", "-type", "SPARSE", "-volname", "varvocold", self.dir + "/cold"], check=True, capture_output=True)
        os.mkdir(self.mnt)
        self.attach()
        atexit.register(self.drop)

    def attach(self):
        subprocess.run(["hdiutil", "attach", self.file, "-nobrowse", "-mountpoint", self.mnt], check=True, capture_output=True)

    def detach(self):
        subprocess.run(["hdiutil", "detach", self.mnt], check=True, capture_output=True)

    def drop(self):
        subprocess.run(["hdiutil", "detach", "-force", self.mnt], capture_output=True)
        shutil.rmtree(self.dir, ignore_errors=True)


def recall(*flags):
    if "--cold" in flags:
        keep_sudo()  # at the start: the first purge comes minutes later, after loading
    texts, emb, picks, queries, qemb, exact = setup()
    image = Image() if "--cold-image" in flags else None
    if image:
        path = image.mnt + "/recall"
        store = varvo.Store.create(path, MODEL, 384, strength_weight=0.0, rotation_seed=1)
    else:
        store = fresh_store("recall")
    t = time.perf_counter()
    ids = store.write_many(texts, emb.tolist())
    store.flush()
    load_s = time.perf_counter() - t
    store.sleep()  # writes each cluster's cache file, as a store in use has; without it recall reads whole segments
    index = {id_: i for i, id_ in enumerate(ids)}

    def run(probe):
        found, source, times = 0, 0, []
        for qi in range(len(queries)):
            t = time.perf_counter()
            hits = store.recall("", qemb[qi].tolist(), k=10, probe=probe, meaning_weight=1.0)
            times.append(time.perf_counter() - t)
            got = {index[h[0]] for h in hits}
            found += len(got & set(exact[qi].tolist()))
            source += int(picks[qi]) in got
        return {"recall_at_10": round(found / (10 * len(queries)), 4), "source_in_top10": round(source / len(queries), 4), **ms(times)}

    rows = {}
    for probe in [1, 3, 6, 12, 16, 20, 24, 28, 32]:
        run(probe)  # warm the page cache
        rows[probe] = {"warm": run(probe)}
        if "--cold" in flags and probe in (12, 24):
            # Empty the page cache before every query; the open store keeps its indexes in RAM, as an agent would.
            times = []
            for qi in range(30):
                subprocess.run(["sudo", "-n", "purge"], check=True)
                t = time.perf_counter()
                store.recall("", qemb[qi].tolist(), k=10, probe=probe, meaning_weight=1.0)
                times.append(time.perf_counter() - t)
            rows[probe]["cold"] = {"queries": len(times), **ms(times)}
        if image and probe in (12, 24):
            # The store's disk unmounted and mounted again before every query, so none of its
            # files is cached; the store is opened (timed apart), then one query is timed.
            opens, times = [], []
            store.close()
            for qi in range(30):
                image.detach()
                image.attach()
                t = time.perf_counter()
                store = varvo.Store.open(path)
                opens.append(time.perf_counter() - t)
                t = time.perf_counter()
                store.recall("", qemb[qi].tolist(), k=10, probe=probe, meaning_weight=1.0)
                times.append(time.perf_counter() - t)
                store.close()
            store = varvo.Store.open(path)
            rows[probe]["cold_after_remount"] = {"queries": len(times), **ms(times), "open": ms(opens)}
        print(probe, rows[probe], flush=True)
    exact_source = float(np.mean([int(picks[i]) in set(exact[i].tolist()) for i in range(len(queries))]))
    clusters = store.cluster_count()
    store.close()
    return {"model": MODEL, "memories": len(texts), "queries": len(queries), "clusters": clusters, "load_seconds": round(load_s, 1),
            "exact_source_in_top10": round(exact_source, 4), "by_probe": rows}


def locomo():
    path = DATA / "locomo10.json"
    if not path.exists():
        DATA.mkdir(exist_ok=True)
        urllib.request.urlretrieve(LOCOMO_URL, path)
    weights = [round(w / 10, 1) for w in range(11)]
    scores = {w: [] for w in weights}
    by_cat = {w: {} for w in weights}
    for n, sample in enumerate(json.loads(path.read_text())):
        conv = sample["conversation"]
        turns = [t for k, v in conv.items() if k.startswith("session_") and isinstance(v, list) for t in v]
        texts = [f"{t['speaker']}: {t['text']}" for t in turns]
        store = fresh_store(f"locomo{n}")
        ids = store.write_many(texts, embed(texts).tolist())
        dia = {id_: t["dia_id"] for id_, t in zip(ids, turns)}
        known = set(dia.values())
        qas = []
        for qa in sample["qa"]:
            ev = {e.strip() for x in qa.get("evidence", []) for e in x.split(";")} & known
            if qa.get("category") != 5 and ev:
                qas.append((qa["question"], ev, qa["category"]))
        qemb = embed([q for q, _, _ in qas], QUERY_PREFIX)
        for (q, ev, cat), e in zip(qas, qemb):
            for w in weights:
                got = {dia[h[0]] for h in store.recall(q, e.tolist(), k=10, meaning_weight=w)}
                s = len(got & ev) / len(ev)
                scores[w].append(s)
                by_cat[w].setdefault(cat, []).append(s)
        store.close()
    table = {w: round(float(np.mean(v)), 4) for w, v in scores.items()}
    best = max(table, key=table.get)
    cats = {name: {c: round(float(np.mean(v)), 4) for c, v in sorted(by_cat[w].items())} for name, w in [("keyword", 0.0), ("meaning", 1.0), ("best", best)]}
    print(table)
    return {"model": MODEL, "questions": len(scores[0.0]), "share_of_evidence_in_top10_by_meaning_weight": table, "best_meaning_weight": best,
            "by_category": cats, "category_names": {1: "multi-hop", 2: "temporal", 3: "open-domain", 4: "single-hop"}}
