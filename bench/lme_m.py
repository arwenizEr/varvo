"""LongMemEval-M retrieval on all 500 questions: are a question's answer sessions in the top 5 / 10?

The 2.7 GB file is streamed once into unique rounds (questions share most of their sessions), the
unique rounds are embedded once into a resumable memory-mapped array, then each question gets its
own store, as for LongMemEval-S. Costs nothing: no LLM is asked.
"""
import collections, hashlib, json, time
import numpy as np
from answer import LME, rounds
from retrieval import embed, fresh_store, QUERY_PREFIX

M_URL = "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_m_cleaned.json"
SRC, OUT = LME / "longmemeval_m_cleaned.json", LME / "m"


def index():
    """One pass over the file: unique round texts, and per question the rounds it holds."""
    if (OUT / "questions.jsonl").exists():
        return
    import ijson, urllib.request
    if not SRC.exists():
        urllib.request.urlretrieve(M_URL, SRC)
    OUT.mkdir(parents=True, exist_ok=True)
    seen, n = {}, 0
    # written under .tmp names and renamed when complete: an interrupted pass is redone, never used
    with open(SRC, "rb") as f, open(OUT / "texts.jsonl.tmp", "w") as texts, open(OUT / "questions.jsonl.tmp", "w") as qs:
        for x in ijson.items(f, "item"):
            rs = rounds(x)
            refs = []
            for sid, t in rs:
                k = hashlib.sha1(t.encode()).hexdigest()
                if k not in seen:
                    seen[k] = len(seen)
                    texts.write(json.dumps(t) + "\n")
                refs.append([sid, seen[k]])
            qs.write(json.dumps({k: x[k] for k in ("question_id", "question_type", "question", "answer_session_ids")} | {"rounds": refs}) + "\n")
            n += 1
            print(f"indexed {n} questions, {len(seen)} unique rounds", flush=True)
    (OUT / "texts.jsonl.tmp").rename(OUT / "texts.jsonl")
    (OUT / "questions.jsonl.tmp").rename(OUT / "questions.jsonl")  # last: its presence means done


def embedded():
    """The unique rounds' embeddings, computed in chunks that survive an interruption."""
    texts = [json.loads(l) for l in open(OUT / "texts.jsonl")]
    done_path = OUT / "embedded"
    e = np.lib.format.open_memmap(OUT / "embeddings.npy", mode="r+" if (OUT / "embeddings.npy").exists() else "w+", dtype=np.float32, shape=(len(texts), 384))
    done = int(done_path.read_text()) if done_path.exists() else 0
    step, t0 = 8192, time.perf_counter()
    while done < len(texts):
        e[done:done + step] = embed(texts[done:done + step])
        e.flush()
        done = min(done + step, len(texts))
        done_path.write_text(str(done))
        print(f"embedded {done}/{len(texts)} ({(time.perf_counter() - t0) / 60:.1f} min)", flush=True)
    return texts, e


def lme_m():
    index()
    texts, e = embedded()
    score = {s: {5: [], 10: []} for s in ("varvo", "rag")}
    by_type = collections.defaultdict(list)
    for n, l in enumerate(open(OUT / "questions.jsonl")):
        x = json.loads(l)
        if not x["answer_session_ids"]:
            continue  # abstention questions have no session to find
        sids, rows = [r[0] for r in x["rounds"]], [r[1] for r in x["rounds"]]
        gold, q = set(x["answer_session_ids"]), embed([x["question"]], QUERY_PREFIX)[0]
        store = fresh_store("lme-m")
        ids = store.write_many([texts[i] for i in rows], e[rows].tolist())
        pos = {i: j for j, i in enumerate(ids)}
        varvo = [pos[h[0]] for h in store.recall(x["question"], q.tolist(), k=10)]
        store.close()
        rag = list(np.argsort(-(e[rows] @ q))[:10])
        for s, top in (("varvo", varvo), ("rag", rag)):
            for k in (5, 10):
                score[s][k].append(len({sids[i] for i in top[:k]} & gold) / len(gold))
        by_type[x["question_type"]].append(score["varvo"][5][-1])
        print(n, x["question_type"], "varvo top 5", round(score["varvo"][5][-1], 2), "rag", round(score["rag"][5][-1], 2), flush=True)
    mean = lambda v: round(float(np.mean(v)), 4)
    return {
        "questions": len(score["varvo"][5]),
        "unique_rounds": len(texts),
        "answer_sessions_in_top": {s: {k: mean(v) for k, v in score[s].items()} for s in score},
        "varvo_top5_by_type": {t: mean(v) for t, v in sorted(by_type.items())},
    }
