"""MemoryAgentBench, Accurate Retrieval: RULER-QA (arXiv 2507.05257). A long pile of documents is the
memory (1,204 SQuAD documents, 197K tokens; 3,307 HotpotQA documents, 421K tokens, whose questions need
two of them), and 100 questions each. Every document is one memory; the reader sees the k recalled and
answers; scored the benchmark's way, an accepted answer within the reply's answer.

Systems: varvo (recall: meaning and keywords fused), rag (the k documents nearest by meaning).
    VARVO_LLM=mlx:mlx-community/Qwen2.5-7B-Instruct-4bit python3 bench/run.py mab_ar qa1,qa2 10

Test-time learning (`mab_ttl`) and movie recommendation (`mab_recsys`) are below, each with its docstring.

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


TTL = DATA / "memoryagentbench" / "Test_Time_Learning.parquet"


def mab_ttl(k="20", systems="varvo,rag,vote"):
    """MemoryAgentBench Test-Time Learning, its five classification sets: thousands of examples, each a
    text and a bare label number, are the memory (one memory each); a new text's label is answered
    from the k recalled examples by the local 7B, or by their most common label with no model (vote,
    over plain vector search). Recommendation (recsys_redial) is left out: it is scored by a ranked list."""
    import collections

    k, report = int(k), {"llm": answer.LLM, "k": int(k), "runs": {}}
    for r in pq.read_table(TTL).to_pylist():
        name = r["metadata"]["source"]
        if not name.startswith("icl_"):
            continue
        ex = [(m[1].strip(), m[2]) for m in re.finditer(r"(?s)(.*?)\nlabel: (\d+)\n*", r["context"])]
        e = embed([t for t, _ in ex])
        qs = list(r["questions"])
        qe = embed(qs, QUERY_PREFIX)
        import torch

        torch.mps.empty_cache()  # the embedder's GPU memory let go before the reader loads
        store = fresh_store(f"mab-ttl-{name}")
        pos = {i: j for j, i in enumerate(store.write_many([f"{t}\nlabel: {l}" for t, l in ex], e.tolist()))}
        store.flush()
        for system in systems.split(","):
            picks = [np.argsort(-(e @ v))[:k] if system in ("rag", "vote") else [pos[h[0]] for h in store.recall(q, v.tolist(), k=k)] for q, v in zip(qs, qe)]
            if system == "vote":
                said = [collections.Counter(ex[j][1] for j in p).most_common(1)[0][0] for p in picks]
            else:
                prompts = {str(i): "Here are examples of texts, each with its label number:\n\n" + "\n\n".join(f"{ex[j][0]}\nlabel: {ex[j][1]}" for j in p)
                           + f"\n\nWhich label does this text have?\n{q}\nReply with the label number only." for i, (q, p) in enumerate(zip(qs, picks))}
                out = answer.run_batch(f"mab-ttl-{name}-{system}-{k}", prompts, 10, "low")
                said = [(re.findall(r"\d+", out[str(i)]) or [""])[0] for i in range(len(qs))]
            score = [s in a for s, a in zip(said, r["answers"])]
            (TTL.parent / f"details_ttl_{name}_{system}_{k}.json").write_text(json.dumps([{"question": q, "answers": list(a), "said": s, "right": ok} for q, a, s, ok in zip(qs, r["answers"], said, score)], indent=1))
            report["runs"][f"{name}_{system}"] = {"accuracy": round(sum(score) / len(score), 4), "questions": len(score), "examples": len(ex)}
            print(name, system, report["runs"][f"{name}_{system}"], flush=True)
        store.close()
    return report


def _name(text):
    """A name cleaned the benchmark's way (its extract_movie_name / clean_text_elements): no
    parentheses, no leading number, one space between words."""
    text = re.sub(r"\([^()]*\)", "", text.split("/")[-1].replace("_", " ").replace("-", " ").replace(">", " "))
    return re.sub(r"\s+", " ", re.sub(r"^(?:\d+[\.\)、]?\s*[\-\—\–]?\s*)?", "", text)).strip()


def _edits(a, b, cap):
    """Levenshtein distance, or cap once every path is at least that long."""
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (x != y))
        if min(row) >= cap:
            return cap
    return row[-1]


def nearest(item, by_len):
    """The candidate nearest by edit distance (the benchmark's find_nearest_movie): candidates are
    tried by length difference, which bounds the distance from below, so the search stops early."""
    t = item.lower()
    best, pick = 1 << 30, None
    for n in sorted(by_len, key=lambda n: abs(n - len(t))):
        if abs(n - len(t)) >= best:
            break
        for c in by_len[n]:
            d = _edits(t, c.lower(), best)
            if d < best:
                best, pick = d, c
    return pick


def recommended(reply, by_len, seen):
    """The reply's list, the benchmark's way: the text after its first '1.', one item a line, each
    taken to its nearest known name."""
    _, sep, rest = reply.partition("1.")
    items = (rest if sep else reply.replace(",", "\n")).split("\n")
    return [seen.setdefault(x, nearest(x, by_len)) for x in (_name(i.strip()) for i in items)]


RECSYS = (
    "Pretend you are a movie recommender system. You need to recommend movies based on the dialogues you have "
    "memorized. Now I will give you a new conversation between a user and you (a recommender system). Based on the "
    "conversation, you reply me with 20 recommendations without extra sentences. \n\nFor Example:\n\n[Conversation]\n\n"
    "The recommendations are: \n1.movie1\n2.movie2\n...\n\n Here is the conversation: {question} \n\n The recommendations are: \n"
)


def mab_recsys(n="200", k="10", systems="varvo,rag"):
    """MemoryAgentBench Test-Time Learning, movie recommendation (ReDial): 8,928 dialogues between users
    and a recommender are the memory (one memory each); for a new dialogue the local 7B reads the k
    recalled ones and lists 20 movies, with the benchmark's own query. Scored the benchmark's way: each
    listed line goes to the nearest of the 31,161 names in its entity2id.json by edit distance, and
    Recall@1, @5 and @10 count the accepted movies found (Recall@5 is the paper's)."""
    import collections

    ids = json.loads((TTL.parent / "entity2id.json").read_text())  # from the dataset's repo, beside the parquet
    name = {i: _name(e.strip("<>")) for e, i in ids.items()}
    by_len = collections.defaultdict(list)
    for c in set(name.values()):
        by_len[len(c)].append(c)
    r = next(r for r in pq.read_table(TTL).to_pylist() if r["metadata"]["source"].startswith("recsys_"))
    dialogues = [d.strip() for d in re.split(r"\n*Dialogue \d+:\n", r["context"]) if d.strip()]
    qs, gold = list(r["questions"])[: int(n)], [[name[int(i)] for i in a] for a in r["answers"][: int(n)]]
    e = embed(dialogues)
    qe = embed(qs, QUERY_PREFIX)
    import torch

    torch.mps.empty_cache()  # the embedder's GPU memory let go before the reader loads
    store = fresh_store("mab-recsys")
    pos = {i: j for j, i in enumerate(store.write_many(dialogues, e.tolist()))}
    store.flush()
    k, report, seen = int(k), {"llm": answer.LLM, "k": int(k), "dialogues": len(dialogues), "runs": {}}, {}
    for system in systems.split(","):
        picks = [np.argsort(-(e @ v))[:k] if system == "rag" else [pos[h[0]] for h in store.recall(q, v.tolist(), k=k)] for q, v in zip(qs, qe)]
        prompts = {str(i): "Dialogues you have memorized:\n\n" + "\n\n".join(f"Dialogue {m + 1}:\n{dialogues[j]}" for m, j in enumerate(sorted(p)))
                   + "\n\n" + RECSYS.format(question=q) for i, (q, p) in enumerate(zip(qs, picks))}
        out = answer.run_batch(f"mab-recsys-{system}-{k}", prompts, 300, "low")
        lists = [recommended(out[str(i)], by_len, seen) for i in range(len(qs))]
        at = {c: [sum(m in l[:c] for m in g) / len(g) for l, g in zip(lists, gold)] for c in (1, 5, 10)}
        (TTL.parent / f"details_recsys_{system}_{k}.json").write_text(json.dumps([{"question": q[-300:], "gold": g, "listed": l[:10], "recall@5": r5} for q, g, l, r5 in zip(qs, gold, lists, at[5])], indent=1))
        report["runs"][f"recsys_{system}"] = {f"recall@{c}": round(sum(x) / len(x), 4) for c, x in at.items()} | {"questions": len(qs)}
        print(system, report["runs"][f"recsys_{system}"], flush=True)
    store.close()
    return report
