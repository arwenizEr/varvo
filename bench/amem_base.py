"""A-MEM baseline on LoCoMo retrieval: the share of evidence turns among the top 10.

The published library (github.com/agiresearch/A-mem, read at commit ceffb86) recalls by
`search_agentic`: ChromaDB's top k over each note's text, embedded with all-MiniLM-L6-v2, then the
notes linked from those. Its model never changes that ranking: `analyze_content` is never called,
link evolution shows the model neighbours as `memory index:<i>` and stores the indices it answers as
links, while `search_agentic` looks links up by note id, so none resolves; neighbour updates change
context and tags, which are not embedded. The baseline is therefore exact with no model call:
cosine top 10 over the same turns with all-MiniLM-L6-v2 (ChromaDB's L2 on its unit vectors ranks the
same). Varvo runs on the same turns with that model too, and with its default (bge-small).

    bench/.venv/bin/python bench/amem_base.py   (downloads all-MiniLM-L6-v2 once)
"""
import datetime
import json
import os
import pathlib
import shutil
import sys
import tempfile

import numpy as np

import varvo

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run import machine  # noqa: E402

DATA = pathlib.Path(__file__).resolve().parent / "data"
MINILM = "sentence-transformers/all-MiniLM-L6-v2"
BGE = "BAAI/bge-small-en-v1.5"
_models = {}


def embed(model, texts, query=False):
    if model == MINILM:  # as A-MEM loads it: sentence-transformers (fastembed doesn't ship it)
        from sentence_transformers import SentenceTransformer
        _models.setdefault(model, SentenceTransformer(model, device="cpu"))
        return _models[model].encode(texts, normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)
    if model not in _models:
        from fastembed import TextEmbedding
        from varvo.mcp_server import model_cache
        _models[model] = TextEmbedding(model_name=model, cache_dir=model_cache())
    m = _models[model]
    return np.array(list(m.query_embed(texts) if query else m.passage_embed(texts)), dtype=np.float32)


def main():
    scores = {"A-MEM (all-MiniLM-L6-v2)": [], "Varvo (all-MiniLM-L6-v2)": [], "Varvo (bge-small, default)": []}
    for sample in json.loads((DATA / "locomo10.json").read_text()):
        conv = sample["conversation"]
        turns = [t for k, v in conv.items() if k.startswith("session_") and isinstance(v, list) for t in v]
        texts = [f"{t['speaker']}: {t['text']}" for t in turns]
        known = {t["dia_id"] for t in turns}
        qas = [(qa["question"], ev) for qa in sample["qa"] if qa.get("category") != 5 for ev in [{e.strip() for x in qa.get("evidence", []) for e in x.split(";")} & known] if ev]
        for model in (MINILM, BGE):
            E, Q = embed(model, texts), embed(model, [q for q, _ in qas], query=True)
            if model == MINILM:
                for qi, (_, ev) in enumerate(qas):
                    top = np.argsort(-(E @ Q[qi]))[:10]
                    scores["A-MEM (all-MiniLM-L6-v2)"].append(len({turns[j]["dia_id"] for j in top} & ev) / len(ev))
            d = tempfile.mkdtemp()
            s = varvo.Store.create(d + "/s", model, E.shape[1], strength_weight=0.0)
            dia = {i: t["dia_id"] for i, t in zip(s.write_many(texts, E.tolist()), turns)}
            s.sleep()
            name = "Varvo (all-MiniLM-L6-v2)" if model == MINILM else "Varvo (bge-small, default)"
            scores[name] += [len({dia[h[0]] for h in s.recall(q, Q[qi].tolist(), k=10)} & ev) / len(ev) for qi, (q, ev) in enumerate(qas)]
            s.close()
            shutil.rmtree(d)
    res = {k: round(float(np.mean(v)), 4) for k, v in scores.items()}
    assert len({len(v) for v in scores.values()}) == 1
    print(res, len(scores["A-MEM (all-MiniLM-L6-v2)"]), "questions")
    out = {"machine": machine(), "date": datetime.date.today().isoformat(), "a_mem_commit": "ceffb86", "questions": len(scores["A-MEM (all-MiniLM-L6-v2)"]),
           "metric": "share of evidence turns in the top 10, LoCoMo categories 1-4", "results": res}
    path = pathlib.Path(__file__).parent / "results" / f"amem_base_{out['date']}.json"
    path.write_text(json.dumps(out, indent=1))
    print("wrote", path)


if __name__ == "__main__":
    main()
