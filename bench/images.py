"""Images as memories: a text cue recalling a picture, through an embedder that puts text and images
in one space (CLIP ViT-B/32 by default, 512 numbers, local and free). Flickr30k's 1k test images,
five captions each (the standard retrieval split, nlphuji/flickr_1k_test_image_text_retrieval): each
image is a memory whose text is its file name, and each caption is a cue that should recall its image.

Measured: recall@1, @5 and @10 of exact search over the image embeddings, and of Varvo stores of them
(int8, the default, and float16), by meaning alone; then the same cues against a store that also
holds the pictures as media memories (SPEC "Media") beside text memories: every image's other four
captions, or 2,500 captions of other images only, or 20,000 such texts after a sleep has split the
store into clusters. Each with no filter (CLIP scores text against text far higher than against
images, so a text cue recalls texts), by kind (`kinds=["image"]`), and by source (the pictures were
written by a tool), which filters as well but reads only the clusters nearest the cue.

    python3 bench/run.py images
"""
import csv
import json
import shutil

import numpy as np

import varvo
from retrieval import DATA

URL = "https://huggingface.co/datasets/nlphuji/flickr_1k_test_image_text_retrieval/resolve/main/"
FOLDER = DATA / "flickr1k"


def data():
    """The image paths and their five captions each. Downloads and unpacks the set once."""
    if not (FOLDER / "img").exists():
        import urllib.request
        import zipfile

        FOLDER.mkdir(parents=True, exist_ok=True)
        for f in ("images_flickr_1k_test.zip", "test_1k_flickr.csv"):
            urllib.request.urlretrieve(URL + f, FOLDER / f)
        zipfile.ZipFile(FOLDER / "images_flickr_1k_test.zip").extractall(FOLDER / "img")
    rows = list(csv.DictReader(open(FOLDER / "test_1k_flickr.csv", encoding="utf-8")))
    return [FOLDER / "img" / "images_flickr_1k_test" / r["filename"] for r in rows], [json.loads(r["raw"]) for r in rows]


def hits_at(ranked, truth, ks=(1, 5, 10)):
    return {f"recall@{k}": round(sum(t in r[:k] for r, t in zip(ranked, truth)) / len(truth), 4) for k in ks}


def store(name, dims, encoding):
    path = DATA / "stores" / name
    shutil.rmtree(path, ignore_errors=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path, varvo.Store.create(str(path), "clip-ViT-B-32", dims, strength_weight=0.0, rotation_seed=1, encoding=encoding)


def images(model="sentence-transformers/clip-ViT-B-32"):
    from PIL import Image
    from sentence_transformers import SentenceTransformer

    paths, captions = data()
    m = SentenceTransformer(model, device="cpu")
    pics = m.encode([Image.open(p).convert("RGB") for p in paths], batch_size=32, normalize_embeddings=True, convert_to_numpy=True)
    cues = [c for cs in captions for c in cs]
    truth = [i for i, cs in enumerate(captions) for _ in cs]
    ce = m.encode(cues, batch_size=256, normalize_embeddings=True, convert_to_numpy=True)
    dims = pics.shape[1]
    report = {"model": model, "images": len(paths), "cues": len(cues), "dims": dims}
    report["exact"] = hits_at([list(np.argsort(-(pics @ v))[:10]) for v in ce], truth)
    # text against text, text against images: the gap a mixed store has to cross
    report["mean_cosine"] = {"caption_to_its_image": round(float(np.mean([ce[j] @ pics[t] for j, t in enumerate(truth)])), 4),
                             "caption_to_another_caption_of_its_image": round(float(np.mean([ce[j] @ ce[j + 1] for j in range(0, len(cues), 5)])), 4)}
    for encoding in ("int8", "float16"):
        path, s = store(f"images-{encoding}", dims, encoding)
        index = {s.write(p.name, v.tolist()): i for i, (p, v) in enumerate(zip(paths, pics))}
        s.flush()
        ranked = [[index[h[0]] for h in s.recall(c, v.tolist(), 10, None, 1.0)] for c, v in zip(cues, ce)]
        report[encoding] = hits_at(ranked, truth)
        s.close()
        shutil.rmtree(path, ignore_errors=True)
    def mixed(name, texts, sought, sleep=False, probe_all=False):
        """A store of the pictures, as media memories written by a tool, and the given (text,
        embedding) pairs; each sought cue's picture recalled with no filter, by kind, and by source.
        With sleep, the store splits into clusters first."""
        path, s = store(name, dims, "int8")
        index = {s.write(p.name, v.tolist(), trust=1, source_kind=2, media=json.dumps({"type": "image/jpeg", "uri": str(p)})): i for i, (p, v) in enumerate(zip(paths, pics))}
        for c, v in texts:
            s.write(c, v.tolist())
        s.flush()
        if sleep:
            s.sleep()
        out = {"text_memories": len(texts), "clusters": s.stats()["clusters"]}
        truths = [truth[j] for j in sought]
        runs = {"no_filter": {}, "by_kind": {"kinds": ["image"]}, "by_source": {"sources": ["tool"]}}
        if probe_all:
            runs["by_kind_every_cluster"] = {"kinds": ["image"], "probe": 100_000}
        for run, kw in runs.items():
            probe = kw.pop("probe", None)
            ranked = [[index.get(h["id"], -1) for h in s.search(cues[j], ce[j].tolist(), 10, probe, 1.0, **kw)] for j in sought]
            out[run] = hits_at(ranked, truths)
        s.close()
        shutil.rmtree(path, ignore_errors=True)
        return out

    # each image's captions 2 to 5 are text memories, its first caption the cue
    first = list(range(0, len(cues), 5))
    report["own_captions"] = mixed("images-mixed", [(cues[j], ce[j]) for j in range(len(cues)) if j % 5], first)
    # texts about other things only: the first half's captions are text memories, the second half's
    # images are recalled by their first caption, so no text in the store is about the image sought
    half = len(paths) // 2
    sought = list(range(half * 5, len(cues), 5))
    report["unrelated_texts"] = mixed("images-apart", [(cues[j], ce[j]) for j in range(half * 5)], sought)
    report["unrelated_texts_exact_images_only"] = hits_at([list(np.argsort(-(pics @ ce[j]))[:10]) for j in sought], [truth[j] for j in sought])
    # many texts, so the store splits and the clusters nearest a text cue hold only texts: the first
    # half's captions eight times, each copy moved a little
    rng = np.random.default_rng(1)
    many = [(f"{r} {cues[j]}", (lambda v: v / np.linalg.norm(v))(ce[j] + rng.normal(0, 0.02, dims) * (r > 0))) for r in range(8) for j in range(half * 5)]
    report["many_texts_after_sleep"] = mixed("images-many", many, sought, sleep=True, probe_all=True)
    return report



PAIRS = {"Qdrant/clip-ViT-B-32-text": "Qdrant/clip-ViT-B-32-vision", "nomic-ai/nomic-embed-text-v1.5": "nomic-ai/nomic-embed-vision-v1.5",
         "jinaai/jina-clip-v1": "jinaai/jina-clip-v1"}


def image_models(*names):
    """The text and image model pairs FastEmbed runs on the CPU, as varvo-mcp would: exact recall@k of
    Flickr30k's 1k pictures from their captions, and the mean cosine of a caption to its picture and
    to another caption of it; then the best pair's text model on BEIR sets against bge-small, the MCP
    server's default, as a store of text it would also be."""
    from fastembed import ImageEmbedding, TextEmbedding
    from domains import measure

    paths, captions = data()
    cues = [c for cs in captions for c in cs]
    truth = [i for i, cs in enumerate(captions) for _ in cs]
    unit = lambda x: x / np.linalg.norm(x, axis=1, keepdims=True)
    out = {}
    for text_model, image_model in PAIRS.items():
        pics = unit(np.array(list(ImageEmbedding(image_model).embed([str(p) for p in paths], batch_size=32))))
        q = unit(np.array(list(TextEmbedding(text_model).query_embed(cues))))
        out[text_model] = {"image_model": image_model, "dims": pics.shape[1], **hits_at([list(np.argsort(-(pics @ v))[:10]) for v in q], truth),
                           "caption_to_its_image": round(float(np.mean([q[j] @ pics[t] for j, t in enumerate(truth)])), 4),
                           "caption_to_another_caption": round(float(np.mean([q[j] @ q[j + 1] for j in range(0, len(cues), 5)])), 4)}
        print(text_model, out[text_model], flush=True)
    for n in names or ("scifact", "nfcorpus"):
        for m in ("BAAI/bge-small-en-v1.5", "jinaai/jina-clip-v1"):
            r = measure(n, m)
            out[f"{n} {m}"] = r
            print(n, m, r["systems"], flush=True)
    return out


if __name__ == "__main__":  # a self-check of the scoring, no model
    assert hits_at([[3, 1], [0, 2]], [1, 5], (1, 2)) == {"recall@1": 0.0, "recall@2": 0.5}
    print("ok")
