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
    made_once()
