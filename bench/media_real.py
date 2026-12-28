"""remember_file with real models: Whisper on speech (made with macOS `say`), BLIP captions of
Flickr photos, and a video embedded by jina-clip from its frames. One model at a time.

    bench/.venv/bin/python bench/media_real.py        # macOS (`say`); needs bench/data/flickr1k
"""
import csv, gc, os, subprocess, sys, tempfile, time, json
import numpy as np, av
from PIL import Image
import varvo
from varvo.media import hf_describer, video_embedder
from varvo.mcp_server import fastembed_model, fastembed_image

work = tempfile.mkdtemp()
said = "We moved the product launch to Friday the ninth because the payment provider needs two more days for review."
aiff = os.path.join(work, "standup.aiff"); subprocess.run(["say", "-o", aiff, said], check=True)
out = {}

# 1. Whisper
t = time.time(); d = hf_describer("openai/whisper-small", kind="audio")
heard = d(aiff); out["whisper"] = {"said": said, "heard": heard, "seconds": round(time.time() - t, 1)}
print("whisper:", heard); del d; gc.collect()

# 2. BLIP caption on Flickr photos
rows = list(csv.DictReader(open("bench/data/flickr1k/test_1k_flickr.csv")))[:3]
imgdir = "bench/data/flickr1k/img/images_flickr_1k_test"
cap = hf_describer("Salesforce/blip-image-captioning-base", kind="image")
out["blip"] = []
for r in rows:
    p = os.path.join(imgdir, r["filename"])
    c = cap(p); out["blip"].append({"file": r["filename"], "caption": c, "reference": json.loads(r["raw"])[0]}); print("blip:", c, "| ref:", json.loads(r["raw"])[0])
del cap; gc.collect()

# 3. jina-clip video: frames from three photos plus the speech, then a store with remember_file
pics = [os.path.join(imgdir, r["filename"]) for r in list(csv.DictReader(open("bench/data/flickr1k/test_1k_flickr.csv")))[:40]]
mp4 = os.path.join(work, "clip.mp4")
with av.open(mp4, "w") as o:
    v = o.add_stream("libx264", rate=2); v.width, v.height, v.pix_fmt = 320, 240, "yuv420p"
    for p in pics[:3]:
        for _ in range(4):
            for pk in v.encode(av.VideoFrame.from_image(Image.open(p).convert("RGB").resize((320, 240)))): o.mux(pk)
    for pk in v.encode(): o.mux(pk)
image = fastembed_image("jinaai/jina-clip-v1")
emb = lambda x: image(x) if isinstance(x, str) else image(_save(x))
def _save(pic, n=[0]):
    n[0] += 1; f = os.path.join(work, f"f{n[0]}.png"); pic.save(f); return f
doc, query = fastembed_model("jinaai/jina-clip-v1")
m = varvo.Memory(os.path.join(work, "s"), doc, query, model="jinaai/jina-clip-v1", image=image, embed={"video": video_embedder(emb)})
vid = m.remember_file(mp4, "a clip")
for p in pics[3:40]: m.remember_image(p)
q = json.loads(rows[0]["raw"])[1]  # another person's caption of the video's first picture
hits = m.recall(q, k=5, kinds=["video"]); allhits = m.recall(q, k=5, kinds=["video", "image"])
out["video"] = {"query": q, "video_found_alone": bool(hits) and hits[0]["id"] == vid, "video_rank_among_37_images": next((i + 1 for i, h in enumerate(allhits) if h["id"] == vid), None)}
print("video:", out["video"]); m.close()
import datetime, pathlib, platform
out = {"machine": {"chip": platform.processor() or platform.machine(), "macos": platform.mac_ver()[0]}, "date": datetime.date.today().isoformat(), **out}
path = pathlib.Path(__file__).parent / "results" / f"media_real_{out['date']}.json"
json.dump(out, open(path, "w"), indent=1)
print("wrote", path)
