"""varvo.media.generated: a generative model's output made once; and late-interaction reranking.

    bench/.venv/bin/python bench/tests/test_generated.py
"""
import os
import tempfile

import numpy as np

import varvo
from varvo.mcp_server import late_interaction
from varvo.media import generated


def maxsim():
    """Each query token's best match in a text, summed; a stand-in model gives the vectors."""
    vecs = {"q": np.array([[1.0, 0.0], [0.0, 1.0]]), "a": np.array([[1.0, 0.0], [0.5, 0.5]]), "b": np.array([[0.0, 1.0], [0.9, 0.1]])}

    class Model:
        def query_embed(self, qs):
            return (vecs[q] for q in qs)

        def embed(self, texts):
            return (vecs[t] for t in texts)

    assert late_interaction(Model())("q", ["a", "b"]) == [1.5, 1.9]
    print("ok: maxsim")


def token_cache():
    """A late-interaction reranker embeds each memory's text once: later recalls, and a reopened
    store, read the token vectors from the store's cache."""
    embedded = []

    class Model:
        def query_embed(self, qs):
            return (np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]) for _ in qs)

        def embed(self, texts):
            embedded.extend(texts)
            return (np.array([[t.count("a"), t.count("b"), 1.0], [len(t) % 3, 1.0, 0.5]], dtype=np.float32) for t in texts)

    words = lambda t: [float(t.count(c)) for c in "aeiourstln"] + [0.1]
    path = tempfile.mkdtemp() + "/s"
    varvo.Memory(path, words, words, model="stand-in").close()
    for k in ("tokens.free_floor_percent", "tokens.free_floor_mb"):
        varvo.Store.set_setting(path, k, "0")  # the floor is tested in Rust; this disk may be nearly full
    memory = varvo.Memory(path, words, words, model="stand-in", rerank=late_interaction(Model(), "stand-in-colbert"))
    for t in ["a banana", "a bob", "abba", "baobab", "nothing"]:
        memory.remember(t)
    first = [h["id"] for h in memory.recall("ab", k=3)]
    n = len(embedded)
    assert n == 5, embedded
    assert [h["id"] for h in memory.recall("ab", k=3)] == first and len(embedded) == n, "the second recall embeds nothing"
    memory.close()
    memory = varvo.Memory(path, words, words, model="stand-in", rerank=late_interaction(Model(), "stand-in-colbert"))
    assert [h["id"] for h in memory.recall("ab", k=3)] == first and len(embedded) == n, "a reopened store reads them from disk"
    memory.close()
    print("ok: token cache")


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
    maxsim()
    token_cache()
    made_once()
