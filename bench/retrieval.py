"""Phase 3 retrieval benchmarks: recall@10 vs exact search on real sentences, and LoCoMo evidence retrieval.

Data and embeddings are cached in bench/data/ (not committed).
"""

import json
import pathlib
import shutil
import subprocess
import time
import urllib.request

import numpy as np

import silt_memory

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
    path.parent.mkdir(parents=True, exist_ok=True)
    # these benchmarks measure the index and keyword fusion, so strength stays out of the ranking
    return silt_memory.Store.create(str(path), MODEL, 384, strength_weight=0.0, **kw)


def ms(xs):
    xs = sorted(xs)
    return {"typical_ms": round(xs[len(xs) // 2] * 1e3, 2), "slowest_1pct_ms": round(xs[int(len(xs) * 0.99)] * 1e3, 2)}


def recall(*flags):
    texts = cached("sentences.json", sentences)
    emb = cached("sentences_bge-small.npy", lambda: embed(texts))
    rng = np.random.default_rng(0)
    picks = rng.choice(len(texts), 500, replace=False)

    def half(i):
        words = texts[i].split()
        keep = sorted(rng.choice(len(words), max(1, len(words) // 2), replace=False))
        return " ".join(words[j] for j in keep)

    queries = cached("queries.json", lambda: [half(int(i)) for i in picks])
    qemb = embed(queries)
    exact = np.argsort(-(qemb @ emb.T), axis=1)[:, :10]

    store = fresh_store("recall")
    t = time.perf_counter()
    ids = store.write_many(texts, emb.tolist())
    store.flush()
    load_s = time.perf_counter() - t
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
