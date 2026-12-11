"""Do two runs over the same embeddings recall alike? 200 LoCoMo questions (answer.sample), one store
per conversation built `runs` times, the top 20 compared with the first run's: in order, as a set,
and the share of answer sessions recalled. `seed` is the rotation seed each store gets (SPEC #186);
`random` gives each store its own, as stores did before.

    python3 bench/run.py rotation_noise 200 5 random
    python3 bench/run.py rotation_noise 200 5 1
"""
import collections

import numpy as np

import answer
from retrieval import QUERY_PREFIX, embed, fresh_store


def rotation_noise(n="200", runs="5", seed="1"):
    qs = answer.sample(answer.locomo_questions(), int(n))
    by = collections.defaultdict(list)
    for x in qs:
        by[x["question_id"].split("-")[0]].append(x)
    qv = dict(zip((x["question_id"] for x in qs), embed([x["question"] for x in qs], QUERY_PREFIX)))
    out = []
    for _ in range(int(runs)):
        found, tops = {}, {}
        for conv, xs in by.items():
            rs = answer.rounds(xs[0])
            texts = [t for _, t in rs]
            store = fresh_store(f"noise-{conv}", rotation_seed=None if seed == "random" else int(seed))
            pos = {i: j for j, i in enumerate(store.write_many(texts, answer.embeddings(texts).tolist()))}
            for x in xs:
                tops[x["question_id"]] = top = [pos[h[0]] for h in store.recall(x["question"], qv[x["question_id"]].tolist(), k=20)]
                if x["answer_session_ids"]:
                    found[x["question_id"]] = len({rs[i][0] for i in top} & set(x["answer_session_ids"])) / len(x["answer_session_ids"])
            store.close()
        out.append((found, tops))
    f0, t0 = out[0]
    return {"questions": len(qs), "runs": int(runs), "seed": seed,
            "answer_sessions_recalled": [round(float(np.mean(list(f.values()))), 4) for f, _ in out],
            "top20_order_differs": [sum(t[q] != t0[q] for q in t0) for _, t in out[1:]],
            "top20_set_differs": [sum(set(t[q]) != set(t0[q]) for q in t0) for _, t in out[1:]]}
