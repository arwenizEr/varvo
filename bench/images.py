"""Images as memories: a text cue recalling a picture, through an embedder that puts text and images
in one space (CLIP ViT-B/32 by default, 512 numbers, local and free). Flickr30k's 1k test images,
five captions each (the standard retrieval split, nlphuji/flickr_1k_test_image_text_retrieval): each
image is a memory whose text is its file name, and each caption is a cue that should recall its image.

Measured: recall@1, @5 and @10 of exact search over the image embeddings, and of Varvo stores of them
(int8, the default, and float16), by meaning alone; then the same cues against a store that also
holds 4,000 text memories (every image's other four captions), each image's first caption the cue:
whether a text cue still reaches a picture when texts about it are near, as CLIP scores text against
text higher than text against images; and against 2,500 texts about other images only.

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
    # the same cues in a store that also holds texts: one caption of every other image per cue is
    # too many stores, so each image's captions 2 to 5 are text memories, and only caption 1 cues
    path, s = store("images-mixed", dims, "int8")
    index = {s.write(p.name, v.tolist()): i for i, (p, v) in enumerate(zip(paths, pics))}
    for i, cs in enumerate(captions):
        for c, v in zip(cs[1:], ce[i * 5 + 1:i * 5 + 5]):
            s.write(c, v.tolist())
    s.flush()
    first = list(range(0, len(cues), 5))
    ranked = [[index.get(h[0], -1) for h in s.recall(cues[j], ce[j].tolist(), 10, None, 1.0)] for j in first]
    report["mixed_int8"] = {**hits_at(ranked, [truth[j] for j in first]), "text_memories": 4 * len(paths),
                            "cues_with_no_image_in_top10": sum(all(x == -1 for x in r) for r in ranked)}
    s.close()
    shutil.rmtree(path, ignore_errors=True)
    # texts about other things only: the first half's captions are text memories, the second half's
    # images are recalled by their first caption, so no text in the store is about the image sought
    half = len(paths) // 2
    path, s = store("images-apart", dims, "int8")
    index = {s.write(p.name, v.tolist()): i for i, (p, v) in enumerate(zip(paths, pics))}
    for j in range(half * 5):
        s.write(cues[j], ce[j].tolist())
    s.flush()
    sought = list(range(half * 5, len(cues), 5))
    ranked = [[index.get(h[0], -1) for h in s.recall(cues[j], ce[j].tolist(), 10, None, 1.0)] for j in sought]
    report["unrelated_texts_int8"] = {**hits_at(ranked, [truth[j] for j in sought]), "text_memories": half * 5,
                                      "cues_with_no_image_in_top10": sum(all(x == -1 for x in r) for r in ranked)}
    alone = [list(np.argsort(-(pics @ ce[j]))[:10]) for j in sought]  # the same cues over the images alone
    report["unrelated_texts_exact_images_only"] = hits_at(alone, [truth[j] for j in sought])
    s.close()
    shutil.rmtree(path, ignore_errors=True)
    return report


if __name__ == "__main__":  # a self-check of the scoring, no model
    assert hits_at([[3, 1], [0, 2]], [1, 5], (1, 2)) == {"recall@1": 0.0, "recall@2": 0.5}
    print("ok")
