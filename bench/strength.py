"""bench/run.py strength: LoCoMo evidence in the top 10, by recall.strength_weight, with the agent clock moving as an
agent's would: each session written in turn, 10 minutes of agent time per session, then the
questions in order, 20 seconds apart. One fresh store per weight, so uses don't carry over."""
import json, re, shutil
import numpy as np
import silt_memory
from retrieval import DATA, LOCOMO_URL, MODEL, QUERY_PREFIX, embed


def strength(*weights):
    import urllib.request
    path = DATA / "locomo10.json"
    if not path.exists():
        DATA.mkdir(exist_ok=True)
        urllib.request.urlretrieve(LOCOMO_URL, path)
    data = json.loads(path.read_text())
    weights = [float(w) for w in weights] or [0.0, 0.1, 0.3, 0.6]
    scores = {w: [] for w in weights}
    cats = {w: {} for w in weights}
    for n, sample in enumerate(data):
        conv = sample["conversation"]
        keys = sorted((k for k, v in conv.items() if re.fullmatch(r"session_\d+", k) and isinstance(v, list)), key=lambda k: int(k.split("_")[1]))
        sessions = [conv[k] for k in keys]
        texts = [[f"{t['speaker']}: {t['text']}" for t in s] for s in sessions]
        embs = [embed(t) for t in texts]
        qas = []
        for qa in sample["qa"]:
            ev = {e.strip() for x in qa.get("evidence", []) for e in x.split(";")}
            if qa.get("category") != 5 and ev:
                qas.append((qa["question"], ev, qa["category"]))
        qemb = embed([q for q, _, _ in qas], QUERY_PREFIX)
        for w in weights:
            path = DATA / "stores" / f"strength{n}"; shutil.rmtree(path, ignore_errors=True)
            s = silt_memory.Store.create(str(path), MODEL, 384, strength_weight=w)
            dia = {}
            for sess, t, e in zip(sessions, texts, embs):
                ids = s.write_many(t, e.tolist())
                dia.update({i: turn["dia_id"] for i, turn in zip(ids, sess)})
                s.advance_agent_clock(600)
            known = set(dia.values())
            for (q, ev, cat), e in zip(qas, qemb):
                ev = ev & known
                if not ev:
                    continue
                got = {dia[h[0]] for h in s.recall(q, e.tolist(), k=10)}
                sc = len(got & ev) / len(ev)
                scores[w].append(sc); cats[w].setdefault(cat, []).append(sc)
                s.advance_agent_clock(20)
            s.close(); shutil.rmtree(path)
        print(n, {w: round(float(np.mean(v)), 4) for w, v in scores.items()}, flush=True)
    return {"model": MODEL, "questions": len(scores[weights[0]]), "agent_minutes_per_session": 10, "agent_seconds_per_question": 20,
            "evidence_in_top10_by_strength_weight": {w: round(float(np.mean(v)), 4) for w, v in scores.items()},
            "by_category": {w: {c: round(float(np.mean(v)), 4) for c, v in sorted(cats[w].items())} for w in weights},
            "category_names": {1: "multi-hop", 2: "temporal", 3: "open-domain", 4: "single-hop"}}
