"""How much of a context repeats from one turn to the next (SPEC "Assemble context",
recall.context_keep_order): LoCoMo's conversations replayed turn by turn, each turn's text the cue,
a context of 4,000 characters assembled each turn. A model server or provider reuses its work on a
prompt only as far as its bytes repeat from the start, so the measure is the share of each context
that is a byte-for-byte prefix of the turn before's. Rank order against keeping the last context's
memories in their order.

    python3 bench/run.py prefix
"""
import json
import shutil

import numpy as np
import silt_memory

from retrieval import DATA, MODEL, QUERY_PREFIX, embed


def prompt(c):
    stable, _, fresh, _ = c
    return stable + "".join(h[1] + "\n" for h in fresh)


def prefix(budget="4000", turns="400"):
    convs = json.load(open(DATA / "locomo10.json"))
    out = {}
    for keep in (False, True):
        shares, lens = [], []
        for n, c in enumerate(convs[:5]):
            conv = c["conversation"]
            keys = sorted((k for k in conv if k.startswith("session_") and isinstance(conv[k], list)), key=lambda k: int(k.split("_")[1]))
            said = [t["text"] for k in keys for t in conv[k]]
            path = DATA / "stores" / f"prefix-{n}"
            shutil.rmtree(path, ignore_errors=True)
            s = silt_memory.Store.create(str(path), MODEL, 384)
            s.write_many(said, embed(said).tolist())
            s.close()
            silt_memory.Store.set_setting(str(path), "recall.context_keep_order", "true" if keep else "false")
            s = silt_memory.Store.open(str(path))
            cues = said[: int(turns)]
            q = embed(cues, QUERY_PREFIX)
            last = None
            for cue, e in zip(cues, q):
                c = s.assemble_context(cue, e.tolist(), int(budget))
                p = prompt(c)
                if last is not None and p:
                    same = len(__import__("os").path.commonprefix([p, last]))
                    shares.append(same / len(p))
                    lens.append(same)
                last = p
            s.close()
            shutil.rmtree(path)
        name = "keeping order" if keep else "rank order"
        out[name] = {"turns": len(shares), "prefix_share_mean": round(float(np.mean(shares)), 4), "prefix_chars_mean": round(float(np.mean(lens)), 1), "turns_with_half_or_more_reused": round(float(np.mean([x >= 0.5 for x in shares])), 4)}
        print(name, out[name], flush=True)
    return out
