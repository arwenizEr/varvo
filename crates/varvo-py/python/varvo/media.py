"""Any file as a memory: the models that describe or embed images, audio and video.

`Memory.remember_file(path)` stores a file (it stays where it is) under two kinds of plug-in, keyed
by the media type's first part (`image`, `audio`, `video`, `application`):

- a describer, `describe(path) -> str`: what the file says or shows, in words (a transcript, a
  caption, OCR). The words become the memory's text, so it is found by meaning and by exact words,
  with any text embedder.
- an embedder, `embed(path) -> vector`: the file in the same space as text queries (CLIP for
  pictures), so it is found by what it looks like as well.

`hf_describer` makes a describer from any Hugging Face `transformers` pipeline that turns a file
into text; `video_embedder` makes a video embedder from a picture embedder. Audio and video are
decoded with PyAV (`pip install av`), which brings its own ffmpeg.
"""
from typing import Callable, List, Optional

# the pipeline task that turns a file of each kind into words, when none is given
TASKS = {"audio": "automatic-speech-recognition", "video": "automatic-speech-recognition", "image": "image-to-text"}


def kind_of(mime: str) -> str:
    """A media type's first part, as recall's `kinds` filter names it."""
    return (mime or "application/octet-stream").split("/")[0]


def audio(path: str, rate: int = 16000):
    """The file's sound (an audio file, or a video's soundtrack) as mono float32 at `rate` Hz."""
    import av
    import numpy as np

    with av.open(path) as f:
        if not f.streams.audio:
            return np.zeros(0, dtype=np.float32)
        resampler = av.AudioResampler(format="flt", layout="mono", rate=rate)
        parts = [r.to_ndarray().reshape(-1) for frame in f.decode(audio=0) for r in resampler.resample(frame)]
        parts += [r.to_ndarray().reshape(-1) for r in resampler.resample(None)]  # what the resampler still holds
    return np.concatenate(parts).astype(np.float32) if parts else np.zeros(0, dtype=np.float32)


def frames(path: str, n: int = 8) -> list:
    """`n` pictures spread evenly over a video, as PIL images."""
    import av

    with av.open(path) as f:
        stream = f.streams.video[0]
        total = stream.frames or sum(1 for _ in f.decode(video=0))
    with av.open(path) as f:
        want = {int(total * (i + 0.5) / n) for i in range(n)} if total else set()
        return [fr.to_image() for i, fr in enumerate(f.decode(video=0)) if i in want]


def hf_describer(model: str, task: Optional[str] = None, kind: str = "image", prompt: str = "Describe this in detail.", **kw) -> Callable[[str], str]:
    """describe(path) -> text from a Hugging Face `transformers` pipeline: speech recognition
    (Whisper) for audio and a video's soundtrack, captioning or a vision-language model for
    pictures, OCR models for scanned pages. `task` defaults by `kind`; extra keyword arguments go to
    `pipeline`. The model loads at the first file."""
    import functools

    task = task or TASKS.get(kind, "image-to-text")

    @functools.lru_cache(maxsize=1)
    def pipe():
        from transformers import pipeline

        return pipeline(task, model=model, **kw)

    def describe(path: str) -> str:
        if task == "automatic-speech-recognition":
            sound = audio(path)
            if not len(sound):
                return ""
            out = pipe()({"raw": sound, "sampling_rate": 16000}, return_timestamps=len(sound) > 30 * 16000)
        elif task in ("image-text-to-text", "video-text-to-text"):
            media = {"type": "video" if task.startswith("video") else "image", "url": path}
            out = pipe()(text=[{"role": "user", "content": [media, {"type": "text", "text": prompt}]}], return_full_text=False)
        elif type(pipe()).__name__ == "ImageTextToTextPipeline":
            # transformers 5 runs image-to-text as image-text-to-text: a captioner then needs an empty prompt
            out = pipe()(images=path, text="")
        else:
            out = pipe()(path)
        return text_of(out)

    return describe


def text_of(out) -> str:
    """The words in a pipeline's output, whatever its shape."""
    if isinstance(out, str):
        return out.strip()
    if isinstance(out, list):
        return " ".join(t for t in (text_of(o) for o in out) if t)
    if isinstance(out, dict):
        for k in ("text", "generated_text", "answer", "summary_text", "label"):
            if k in out:
                return text_of(out[k])
    return ""


def video_embedder(image: Callable, n: int = 8, frames_of: Callable[[str, int], list] = frames) -> Callable[[str], List[float]]:
    """embed(path) for videos from a picture embedder: the mean of `n` evenly spread frames,
    normalized, in the picture model's space, so a text query finds the video by what it shows.
    `image` takes a path or a PIL image."""
    import numpy as np

    def embed(path: str) -> List[float]:
        pics = frames_of(path, n)
        if not pics:
            raise ValueError(f"no picture could be read from {path}")
        v = np.stack([np.asarray(image(p), dtype=np.float32) for p in pics])
        v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
        m = v.mean(axis=0)
        return (m / max(float(np.linalg.norm(m)), 1e-12)).tolist()

    return embed


def clap(model: str = "laion/clap-htsat-unfused", device: Optional[str] = None):
    """(text, sound): two embedders in one CLAP model's space, so a text query finds a sound by what
    it sounds like. `text(str) -> vector` embeds queries (and any text memory kept beside the
    sounds); `sound(path) -> vector` embeds an audio file, or a video's soundtrack, decoded at the
    48 kHz CLAP hears. Both are unit length. The model loads at the first call. On ESC-50 (2,000
    clips, 50 classes) a store of clips beside 20,000 sentences, asked with `kinds=["audio"]`,
    found 90.8% of each class's top 10, as exact search over the clips alone did."""
    import numpy as np

    held = {}

    def parts():
        if not held:
            import torch
            from transformers import ClapModel, ClapProcessor

            held["m"] = ClapModel.from_pretrained(model).eval().to(device or "cpu")
            held["p"], held["torch"] = ClapProcessor.from_pretrained(model), torch
        return held["m"], held["p"], held["torch"]

    def unit(x) -> List[float]:
        v = np.asarray(x, dtype=np.float32).reshape(-1)
        return (v / max(float(np.linalg.norm(v)), 1e-12)).tolist()

    def features(out):
        return getattr(out, "pooler_output", out)  # a tensor, or an output holding the projection

    def text(t: str) -> List[float]:
        m, p, torch = parts()
        with torch.no_grad():
            x = p(text=[t], return_tensors="pt", padding=True, truncation=True).to(m.device)
            return unit(features(m.get_text_features(**x))[0].cpu())

    def sound(path: str) -> List[float]:
        wave = audio(path, 48000)
        if not len(wave):
            raise ValueError(f"no sound could be read from {path}")
        m, p, torch = parts()
        with torch.no_grad():
            x = p(audio=[wave], sampling_rate=48000, return_tensors="pt").to(m.device)
            return unit(features(m.get_audio_features(**x))[0].cpu())

    return text, sound


def generated(memory, model: str, prompt: str, run: Callable[[], str], **settings) -> dict:
    """A generative model's output, made once: the file from an earlier call with the same model,
    prompt and settings if it is still there, else `run()`'s (it returns the new file's path),
    remembered with the prompt as its text so recall finds it by kind (`kinds=["image"]`). Returns
    the path, the memory's id and whether it was made now."""
    import hashlib
    import json
    import os

    name = "generated " + hashlib.sha256(json.dumps([model, prompt, settings], sort_keys=True).encode()).hexdigest()[:32]
    held = memory.state_get(name)
    if held:
        was = json.loads(held["value"])
        if os.path.isfile(was["path"]):
            return {**was, "made": False}
    path = os.path.abspath(run())
    id_ = memory.remember_file(path, f"{prompt}\n\n(made by {model})", source="tool", origin=f"generated:{model}")
    memory.state_put(name, json.dumps({"path": path, "id": id_}), held["version"] if held else None)
    return {"path": path, "id": id_, "made": True}
