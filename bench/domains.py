"""Varvo across embedding models and industries: 4 models x 4 BEIR datasets (finance, medicine,
science, health research). Per run, nDCG@10 and recall@100 against BEIR's relevance judgements,
for exact vector search, Varvo by meaning only, and Varvo as it ships (meaning fused with keywords).
Embeddings run locally and are cached per dataset and model; no API is called.
"""
import csv, io, json, math, time, urllib.request
import numpy as np
import varvo
from retrieval import DATA

OUT = DATA / "domains"
# BEIR's datasets as mirrored on Hugging Face (the original server was unreachable)
HF = "https://huggingface.co/datasets/BeIR/{}/resolve/main/{}"
DATASETS = {"fiqa": "finance", "nfcorpus": "medicine", "scifact": "science", "trec-covid": "health research"}
# (model, query prefix, passage prefix): each model's own instructions
MODELS = {
    "BAAI/bge-small-en-v1.5": ("Represent this sentence for searching relevant passages: ", ""),
    "intfloat/e5-base-v2": ("query: ", "passage: "),
    "sentence-transformers/all-mpnet-base-v2": ("", ""),
    "BAAI/bge-large-en-v1.5": ("Represent this sentence for searching relevant passages: ", ""),
    # static models (model2vec): a lookup table, one vector per token, averaged; no network to run
    "minishlab/potion-retrieval-32M": ("", ""),
    "minishlab/potion-multilingual-128M": ("", ""),
    "minishlab/blink-8M": ("", ""),
    "minishlab/blink-multilingual-64M": ("", ""),
    # text and images in one space (SPEC "Media"): what varvo-mcp needs to remember pictures
    "jinaai/jina-clip-v1": ("", ""),
}


def dataset(name):
    """BEIR's corpus, test queries and graded judgements, downloaded once."""
    d = OUT / name
    if not (d / "qrels.json").exists():
        import pyarrow.parquet as pq
        d.mkdir(parents=True, exist_ok=True)
        get = lambda repo, f: urllib.request.urlopen(HF.format(repo, f), timeout=120).read()
        corpus = pq.read_table(io.BytesIO(get(name, "corpus/corpus-00000-of-00001.parquet"))).to_pylist()
        queries = {q["_id"]: q["text"] for q in pq.read_table(io.BytesIO(get(name, "queries/queries-00000-of-00001.parquet"))).to_pylist()}
        qrels = {}
        for row in csv.DictReader(io.StringIO(get(f"{name}-qrels", "test.tsv").decode()), delimiter="\t"):
            if int(row["score"]) > 0:
                qrels.setdefault(row["query-id"], {})[row["corpus-id"]] = int(row["score"])
        (d / "corpus.json").write_text(json.dumps([[c["_id"], (c.get("title", "") + " " + c["text"]).strip()] for c in corpus]))
        (d / "queries.json").write_text(json.dumps({k: queries[k] for k in qrels}))
        (d / "qrels.json").write_text(json.dumps(qrels))  # last: its presence means done
    load = lambda f: json.loads((d / f).read_text())
    return load("corpus.json"), load("queries.json"), load("qrels.json")


_models = {}


def static_model(model):
    """FastEmbed's TextEmbedding when it lists the model, else model2vec's StaticModel."""
    from fastembed import TextEmbedding
    if any(m["model"] == model for m in TextEmbedding.list_supported_models()):
        return TextEmbedding(model)
    from model2vec import StaticModel
    return StaticModel.from_pretrained(model)


def embed(model, texts, prefix):
    if model.startswith(("minishlab/", "jinaai/")):  # through FastEmbed, as varvo-mcp would run it
        if model not in _models:
            _models.clear()
            _models[model] = static_model(model)
        m = _models[model]
        if hasattr(m, "encode"):  # model2vec, for a model FastEmbed doesn't list yet
            v = m.encode([prefix + t for t in texts]).astype(np.float32)
            return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
        # a transformer (jina-clip) on long documents takes far more memory a batch than a lookup table
        return np.array(list(m.embed([prefix + t for t in texts], batch_size=256 if model.startswith("minishlab/") else 8)), dtype=np.float32)
    from sentence_transformers import SentenceTransformer
    if model not in _models:
        _models.clear()  # one model in memory at a time
        _models[model] = SentenceTransformer(model, device="mps")
    # 32 at a time, and the GPU's cache emptied after each chunk: bge-large on long FiQA posts ran
    # out of the Mac's 20 GB of GPU memory at 128
    out = _models[model].encode([prefix + t for t in texts], batch_size=32, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False).astype(np.float32)
    import torch
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    return out


def embedded(name, model, corpus, queries):
    """The corpus and query embeddings, cached; the corpus is embedded in resumable chunks."""
    d = OUT / name / model.replace("/", "__")
    d.mkdir(parents=True, exist_ok=True)
    qp, pp = MODELS[model]
    if not (d / "queries.npy").exists():
        np.save(d / "queries.npy", embed(model, list(queries.values()), qp))
    parts, step = sorted(d.glob("corpus-*.npy")), 8192
    for start in range(len(parts) * step, len(corpus), step):
        np.save(d / f"corpus-{start // step:05d}.npy", embed(model, [t for _, t in corpus[start:start + step]], pp))
        print(f"  {name} {model}: embedded {min(start + step, len(corpus))}/{len(corpus)}", flush=True)
    return np.concatenate([np.load(p) for p in sorted(d.glob("corpus-*.npy"))]), np.load(d / "queries.npy")


def ndcg10(ranked, rel):
    dcg = sum(rel.get(d, 0) / math.log2(i + 2) for i, d in enumerate(ranked[:10]))
    ideal = sum(g / math.log2(i + 2) for i, g in enumerate(sorted(rel.values(), reverse=True)[:10]))
    return dcg / ideal if ideal else 0.0


def recall100(ranked, rel):
    return len(set(ranked[:100]) & set(rel)) / len(rel)


def run(name, model):
    """One dataset and model, its result kept beside its embeddings, so a rerun after a crash skips it."""
    done = OUT / name / model.replace("/", "__") / "result.json"
    if done.exists():
        return json.loads(done.read_text())
    out = measure(name, model)
    done.write_text(json.dumps(out))
    return out


def measure(name, model):
    corpus, queries, qrels = dataset(name)
    E, Q = embedded(name, model, corpus, queries)
    ids = [c for c, _ in corpus]
    qids = list(queries)
    import shutil
    shutil.rmtree(OUT / "store", ignore_errors=True)  # left by an interrupted run
    # no strength in the ranking: each recall records uses, so otherwise every query (and the fused
    # search after the meaning-only one) would be ranked by what the queries before it returned
    store = varvo.Store.create(str(OUT / "store"), model, E.shape[1], strength_weight=0.0)
    t0 = time.perf_counter()
    sid = store.write_many([t for _, t in corpus], E.tolist())
    load_s = time.perf_counter() - t0
    store.sleep()  # writes each cluster's cache file, as a store in use has; without it recall reads whole segments
    row = {i: n for n, i in enumerate(sid)}
    out = {"dataset": name, "industry": DATASETS[name], "model": model, "dims": int(E.shape[1]), "documents": len(corpus), "queries": len(qids), "clusters": store.cluster_count(), "load_seconds": round(load_s, 1)}
    systems = {"exact vector search": [], "Varvo, meaning only": [], "Varvo, meaning only, 64 clusters read": [], "Varvo (meaning + keywords)": []}
    times = []
    for qi, qid in enumerate(qids):
        exact = [ids[j] for j in np.argsort(-(E @ Q[qi]))[:100]]
        t = time.perf_counter()
        meaning = [ids[row[h[0]]] for h in store.recall(queries[qid], Q[qi].tolist(), k=100, meaning_weight=1.0)]
        times.append(time.perf_counter() - t)
        wide = [ids[row[h[0]]] for h in store.recall(queries[qid], Q[qi].tolist(), k=100, probe=64, meaning_weight=1.0)]
        fused = [ids[row[h[0]]] for h in store.recall(queries[qid], Q[qi].tolist(), k=100)]
        for s, ranked in zip(systems, (exact, meaning, wide, fused)):
            systems[s].append((ndcg10(ranked, qrels[qid]), recall100(ranked, qrels[qid])))
    store.close()
    shutil.rmtree(OUT / "store")
    out["systems"] = {s: {"ndcg@10": round(float(np.mean([a for a, _ in v])), 4), "recall@100": round(float(np.mean([b for _, b in v])), 4)} for s, v in systems.items()}
    out["varvo_recall_ms_typical"] = round(sorted(times)[len(times) // 2] * 1e3, 2)
    print(json.dumps(out), flush=True)
    return out


def domains(*names):
    """bench/run.py domains [dataset ...]: every model on the named datasets (all four by default)."""
    names = names or tuple(DATASETS)
    if "download" in names:  # fetch the data and models only: no GPU work
        from sentence_transformers import SentenceTransformer
        for n in DATASETS:
            c, q, _ = dataset(n)
            print(n, len(c), "documents,", len(q), "queries", flush=True)
        for m in MODELS:
            SentenceTransformer(m, device="cpu")
            print("model ready:", m, flush=True)
        return {"downloaded": True}
    return {"runs": [run(n, m) for n in names for m in MODELS]}
