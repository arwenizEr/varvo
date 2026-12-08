"""MemoryAgentBench, Accurate Retrieval: RULER-QA (arXiv 2507.05257). A long pile of documents is the
memory (1,204 SQuAD documents, 197K tokens; 3,307 HotpotQA documents, 421K tokens, whose questions need
two of them), and 100 questions each. Every document is one memory; the reader sees the k recalled and
answers; scored the benchmark's way, an accepted answer within the reply's answer.

Systems: varvo (recall: meaning and keywords fused), rag (the k documents nearest by meaning).
    VARVO_LLM=mlx:mlx-community/Qwen2.5-7B-Instruct-4bit python3 bench/run.py mab_ar qa1,qa2 10

EventQA (`mab_eventqa`): a novel is the memory, cut into passages of about 2,000 characters at
line ends, one memory each; a question lists the events so far and six possible next ones, and
the reader picks one from the k passages recalled for the whole question. Five novels at 64K tokens.
    python3 bench/run.py mab_eventqa 20 10
"""
import json
import re

import numpy as np
import pyarrow.parquet as pq

import answer
from mab import right
from retrieval import DATA, QUERY_PREFIX, embed, fresh_store

FILE = DATA / "memoryagentbench" / "Accurate_Retrieval.parquet"


def prompt(docs, question):
    return (
        "Answer the question from the documents below. Some documents are unrelated; a question may need "
        "two of them.\n\n" + "\n\n".join(f"Document {n}:\n{d}" for n, d in docs)
        + f"\n\nQuestion: {question}\nAnswer as briefly as you can. End with a line 'Answer: <the answer>'."
    )


def mab_ar(sets="qa1,qa2", k="10", systems="varvo,rag"):
    rows = {r["metadata"]["source"]: r for r in pq.read_table(FILE).to_pylist() if r["metadata"]["source"].startswith("ruler_qa")}
    k, report = int(k), {"llm": answer.LLM, "k": int(k), "runs": {}}
    for name, r in rows.items():
        if name.split("_")[1] not in sets.split(","):
            continue
        docs = [(int(n), d.strip()) for n, d in re.findall(r"Document (\d+):\n(.*?)(?=\n\nDocument \d+:\n|\Z)", r["context"], re.S)]
        e = embed([d for _, d in docs])
        qe = embed(list(r["questions"]), QUERY_PREFIX)
        store = fresh_store(f"mab-ar-{name}")
        ids = store.write_many([f"Document {n}:\n{d}" for n, d in docs], e.tolist())
        store.flush()
        by_id = dict(zip(ids, docs))
        for system in systems.split(","):
            prompts = {}
            for i, (q, v) in enumerate(zip(r["questions"], qe)):
                if system == "rag":
                    pick = [docs[j] for j in np.argsort(-(e @ v))[:k]]
                else:
                    pick = [by_id[h[0]] for h in store.recall(q, v.tolist(), k=k)]
                prompts[str(i)] = prompt(pick, q)
            out = answer.run_batch(f"mab-ar-{name}-{system}-{k}", prompts, 200, "low")
            score = [right(out[str(i)], a) for i, a in enumerate(r["answers"])]
            (FILE.parent / f"details_ar_{name}_{system}_{k}.json").write_text(json.dumps([{"question": q, "answers": list(a), "response": out[str(i)], "right": ok} for i, (q, a, ok) in enumerate(zip(r["questions"], r["answers"], score))], indent=1))
            run = {"accuracy": round(sum(score) / len(score), 4), "questions": len(score), "documents": len(docs)}
            report["runs"][f"{name}_{system}"] = run
            print(name, system, run, flush=True)
        store.close()
    return report


def chunks(text, size=2000):
    out, cur = [], ""
    for para in text.split("\n"):
        if cur and len(cur) + len(para) > size:
            out.append(cur.strip())
            cur = ""
        cur += para + "\n"
    return out + ([cur.strip()] if cur.strip() else [])


def event_prompt(passages, question):
    return (
        "Below are passages from a novel, then a question about what happens next in it.\n\n"
        + "\n\n".join(f"Passage {n + 1}:\n{p}" for n, p in enumerate(passages))
        + f"\n\n{question}"  # the benchmark's own instruction: reply with the event alone
    )


def mab_eventqa(n="20", k="10", systems="varvo,rag", size="65536"):
    rows = [r for r in pq.read_table(FILE).to_pylist() if r["metadata"]["source"] == f"eventqa_{size}"]
    k, report = int(k), {"llm": answer.LLM, "k": int(k), "questions_per_novel": int(n), "runs": {}}
    res = {s: [] for s in systems.split(",")}
    books = []
    for r in rows:  # every embedding first: the embedder's GPU memory is let go before the reader loads
        ps, qs = chunks(r["context"]), list(r["questions"])[: int(n)]
        books.append((ps, embed(ps), qs, list(r["answers"])[: int(n)], embed(qs, QUERY_PREFIX)))
    import torch

    torch.mps.empty_cache()
    for b, (ps, e, qs, accepted, qe) in enumerate(books):
        store = fresh_store(f"mab-eventqa-{b}")
        pos = {i: j for j, i in enumerate(store.write_many(ps, e.tolist()))}
        store.flush()
        for system in res:
            prompts = {}
            for i, (q, v) in enumerate(zip(qs, qe)):
                top = np.argsort(-(e @ v))[:k] if system == "rag" else [pos[h[0]] for h in store.recall(q, v.tolist(), k=k)]
                prompts[str(i)] = event_prompt([ps[j] for j in sorted(top)], q)  # in the novel's order
            out = answer.run_batch(f"mab-eventqa-{size}-{b}-{system}-{k}-{n}", prompts, 300, "low")
            res[system] += [right(out[str(i)], a) for i, a in enumerate(accepted)]
            (FILE.parent / f"details_eventqa_{size}_{b}_{system}_{k}.json").write_text(json.dumps([{"question": q, "answers": list(a), "response": out[str(i)], "right": res[system][len(res[system]) - len(qs) + i]} for i, (q, a) in enumerate(zip(qs, accepted))], indent=1))
            print(b, system, sum(res[system]), len(res[system]), flush=True)
        store.close()
    for system, x in res.items():
        report["runs"][f"eventqa_{size}_{system}"] = {"accuracy": round(sum(x) / len(x), 4), "questions": len(x), "novels": len(rows)}
    return report
