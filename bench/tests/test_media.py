"""varvo.media decodes a video's frames and any file's sound with PyAV (skipped without it).

    bench/.venv/bin/python bench/tests/test_media.py
"""
import os
import tempfile

import numpy as np

from varvo.media import hf_describer


def captions():
    """A captioner works whichever pipeline transformers gives for image-to-text: transformers 5
    runs it as image-text-to-text, which needs an empty prompt."""
    import sys
    import types

    calls = []

    class ImageTextToTextPipeline:
        def __call__(self, images=None, text=None):
            calls.append((images, text))
            return [{"input_text": text, "generated_text": "man wearing a hat"}]

    class ImageToTextPipeline:
        def __call__(self, path):
            calls.append((path, None))
            return [{"generated_text": "a dog running"}]

    real = sys.modules.get("transformers")
    for made, said, call in ((ImageTextToTextPipeline, "man wearing a hat", ("p.jpg", "")), (ImageToTextPipeline, "a dog running", ("p.jpg", None))):
        sys.modules["transformers"] = types.SimpleNamespace(pipeline=lambda *a, made=made, **k: made())
        calls.clear()
        assert hf_describer("any-captioner")("p.jpg") == said and calls == [call], calls
    if real is not None:
        sys.modules["transformers"] = real
    else:
        del sys.modules["transformers"]
    print("ok: captions")


captions()
try:
    import av
except ImportError:
    print("skipped: no av")
    raise SystemExit(0)

from varvo.media import audio, frames


def clip(path):
    """3 s at 10 frames a second, each frame a lighter grey, with a 440 Hz tone."""
    with av.open(path, "w") as out:
        v = out.add_stream("libx264", rate=10)
        v.width, v.height, v.pix_fmt = 64, 48, "yuv420p"
        a = out.add_stream("aac", rate=44100, layout="mono")
        for i in range(30):
            for p in v.encode(av.VideoFrame.from_ndarray(np.full((48, 64, 3), i * 8, np.uint8), format="rgb24")):
                out.mux(p)
        tone = (0.3 * np.sin(2 * np.pi * 440 * np.arange(3 * 44100) / 44100)).astype(np.float32)
        for k in range(0, len(tone), 1024):
            f = av.AudioFrame.from_ndarray(tone[None, k:k + 1024], format="fltp", layout="mono")
            f.sample_rate, f.pts = 44100, k
            for p in a.encode(f):
                out.mux(p)
        for s in (v, a):
            for p in s.encode():
                out.mux(p)


def main():
    path = os.path.join(tempfile.mkdtemp(), "clip.mp4")
    clip(path)
    pics = frames(path, 4)
    assert len(pics) == 4 and pics[0].size == (64, 48), (len(pics), pics[0].size)
    shades = [np.asarray(p).mean() for p in pics]
    assert shades == sorted(shades) and shades[-1] - shades[0] > 100, shades  # spread over the clip, in order
    s = audio(path)
    assert abs(len(s) / 16000 - 3) < 0.2, len(s) / 16000  # the soundtrack, at 16 kHz
    assert 0.15 < np.abs(s).max() < 0.4, np.abs(s).max()
    print("ok")


if __name__ == "__main__":
    main()
