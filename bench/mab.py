"""MemoryAgentBench, Conflict Resolution (FactConsolidation, arXiv 2507.05257): numbered facts
arrive in order, and a later fact can overwrite an earlier one about the same thing; every answer
follows the newest fact. Scored the benchmark's way, by the answer text (substring match against
any accepted answer), so no judge model is needed.

Systems:
  full          - every fact in the prompt
  rag           - plain vector search: the k facts nearest the question
  varvo          - every fact written to a Varvo store; recall fuses meaning and keywords
  varvo_rewrite  - the same, but each new fact goes through rewrite on surprise: the local model
                  judges it against the nearest stored fact, and a contradiction replaces it, so
                  recall only finds the newest
  varvo_key      - keyed facts: the local model writes each fact's key (subject | property), and a
                  fact whose key is already held replaces that memory (the old one is archived)
  varvo_key_walk3 - the same, keeping the 5 walked facts nearest the question, in their own list
  varvo_key_qwalk - the walk started from the subjects the question names, not from what recall
                  found: their newest facts, then two hops, in their own list after the hits
  varvo_key_qlib  - the same through the library alone: store.facts_named_in([question], 3)
  varvo_key_qlib4 - the same with four hops, for chains of four relations
  varvo_key_walk - keyed facts, and recall walks from each recalled fact to the facts about the
                  entities it names (two hops), as a graph memory would
  <system>_iter - iterative readout: the reader may ask for up to 3 more lookups before answering

The reader (and varvo_rewrite's judge) is the model in VARVO_LLM, a local MLX one for free runs.
    VARVO_LLM=mlx:mlx-community/Qwen2.5-7B-Instruct-4bit python3 bench/run.py mab 6k sh,mh
"""

import collections
import functools
import json
import re
import string

import numpy as np

import answer
from retrieval import DATA, MODEL, QUERY_PREFIX, embed, fresh_store

# the model that writes and resolves keys, once at write time; the reader's by default
KEY_LLM = __import__("os").environ.get("VARVO_KEY_LLM") or answer.LLM

URL = "https://huggingface.co/datasets/ai-hyz/MemoryAgentBench/resolve/main/data/Conflict_Resolution-00000-of-00001.parquet"
FILE = DATA / "memoryagentbench" / "Conflict_Resolution.parquet"
JUDGE_COS = 0.7  # below this, the nearest stored fact is about something else: no judge call


def rows():
    if not FILE.exists():
        import urllib.request

        FILE.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(URL, FILE)
    import pyarrow.parquet as pq

    return {r["metadata"]["source"].removeprefix("factconsolidation_"): r for r in pq.read_table(FILE).to_pylist()}


def facts(context):
    return [(int(n), f) for n, f in re.findall(r"^(\d+)\. (.*)$", context, re.M)]


def prompt(listed, question):
    return (
        "Here is a knowledge pool of facts, each with its serial number. Newer facts have larger serial "
        "numbers, and when two facts conflict, the newer one is true.\n\n"
        + "\n".join(f"{n}. {f}" for n, f in listed)
        + f"\n\nQuestion: {question}\n"
        "Use the facts above, the newest where they conflict; for a question that needs several facts, "
        "follow them step by step. End with a line 'Answer: <the answer>'."
    )


def readout(store, question, k, lookups=3):
    """Iterative readout: the reader sees what recall found and may ask for up to `lookups` more
    searches (a multi-hop question needs facts about entities the question doesn't name) before it
    answers. Returns the final response."""
    found, query = {}, question
    for step in range(lookups + 1):
        v = embed([query], QUERY_PREFIX)[0]
        for n, f in listed_from(h[1] for h in store.recall(query, v.tolist(), k=k)):
            found[n] = f
        listed = sorted(found.items())
        if step == lookups:
            break
        text, _, _ = answer.ask(
            prompt(listed, question) + "\nIf these facts are not enough, reply with only one line "
            "'Lookup: <what to search for next>' instead of answering.",
            300,
        )
        ask = re.search(r"^Lookup:\s*(.+)$", text.strip(), re.M)
        if not ask or "Answer:" in text:
            return text
        query = ask.group(1).strip()
    return answer.ask(prompt(listed, question), 300)[0]


def walk(store, about, hits, hops=2, per=3):
    """Follows recalled facts to the facts about what they name: a held subject that appears in a
    recalled fact's value brings in that subject's facts (newest versions), up to `hops` times. A
    multi-hop question names only the first entity of its chain."""
    names = sorted(about, key=len, reverse=True)
    found = dict(hits)
    frontier = list(hits.values())
    for _ in range(hops):
        nxt = []
        for f in frontier:
            low = norm(f)
            for name in names:
                if len(name) > 3 and f" {name} " in f" {low} " and not low.startswith(name):
                    for mid in about[name][:per]:
                        cur = store.current(mid)
                        if cur:
                            n, _, text = cur[0].partition(". ")
                            if int(n) not in found:
                                found[int(n)] = text
                                nxt.append(text)
        frontier = nxt
    return sorted(found.items())


def qwalk(store, about, question, hops=2, per=3):
    """The walk from the question itself: the newest facts about each held subject it names, then
    `hops` more steps from those. A chain's question names its first entity, so this follows the
    chain; a single fact's question names one subject, so it adds only that subject's facts."""
    low = norm(question)
    seed = {}
    for name in sorted(about, key=len, reverse=True):
        if len(name) > 3 and f" {name} " in f" {low} ":
            for mid in about[name][:per]:
                cur = store.current(mid)
                if cur:
                    n, _, text = cur[0].partition(". ")
                    seed[int(n)] = text
    return walk(store, about, seed, hops, per) if seed else []


def prompt_two(direct, walked, question):
    """The recalled facts first, then the facts the walk led to, in their own section: a single
    fact's question is answered from the first, a chain's needs both. With nothing walked, the plain
    prompt: the section heading alone changed 6 to 9 single-hop answers in Turkish and Chinese."""
    if not walked:
        return prompt(direct, question)
    return (
        "Here is a knowledge pool of facts, each with its serial number. Newer facts have larger serial "
        "numbers, and when two facts conflict, the newer one is true.\n\n"
        "Facts found for the question:\n" + "\n".join(f"{n}. {f}" for n, f in direct)
        + "\n\nFacts about what those name, for a question that goes through another thing:\n" + "\n".join(f"{n}. {f}" for n, f in walked)
        + f"\n\nQuestion: {question}\n"
        "Use the facts above, the newest where they conflict; for a question that needs several facts, "
        "follow them step by step. End with a line 'Answer: <the answer>'."
    )


def norm(s):
    s = "".join(c for c in s.lower() if c not in string.punctuation)
    return " ".join(w for w in s.split() if w not in ("a", "an", "the"))


def right(response, accepted):
    final = norm(response.rsplit("Answer:", 1)[-1])
    return any(norm(a) and norm(a) in final for a in accepted)


def judge(old, new):
    # The model names each fact's subject and property before deciding. A plain yes-or-no question
    # replaced too much: on the 6k facts it was right in 81% of its replacements (this wording: 98%),
    # and a wrong replacement hides a true fact, while a missed one leaves the reader both.
    text, _, _ = answer.ask(
        "Two statements, the second newer:\n"
        f"1. {old}\n2. {new}\n"
        "First write the subject and the property of each statement, then say whether both the subject and the "
        "property are the same and only the value differs. End with 'Conflict: yes' or 'Conflict: no'.",
        80,
    )
    return "contradicts" if "conflict: yes" in text.lower() else "adds"


class Unnumbered:
    """The store as resolve_key sees it: held facts without the serial this harness puts before each
    text, so a fact reads as the library's caller would have written it."""
    def __init__(self, store):
        self.store = store

    def __getattr__(self, name):
        return getattr(self.store, name)

    def facts_about(self, subject):
        return [(k, re.sub(r"^\d+\. ", "", t), x) for k, t, x in self.store.facts_about(subject)]


def build_keyed(name, fs, e):
    """A store of keyed facts (SPEC "Keyed facts"), exactly as the library makes them: the key from
    the library's prompt (varvo.facts.KEY_PROMPT), resolved against the held keys by the same model
    (varvo.facts.resolve_key), then written with write_keyed. A fact the model gives no key is an
    ordinary memory. Returns (store, memory id -> serial, keys matched, replaced, subject -> ids)."""
    from varvo.facts import KEY_PROMPT, key_from_reply, resolve_key
    store = fresh_store(name)
    serial, matched, replaced, about = {}, 0, 0, {}
    t0 = __import__("time").time()
    for (n, f), v in zip(fs, e):
        k = key_from_reply(answer.ask(KEY_PROMPT.format(fact=f), 64, KEY_LLM)[0])
        if k is None:
            serial[store.write(f"{n}. {f}", v.tolist())] = n
            continue
        # a yes or no takes a few tokens, a key written again more
        k = resolve_key(Unnumbered(store), f, k, lambda p: answer.ask(p, 64 if p.startswith("Fact:") else 4, KEY_LLM)[0], embedding=v.tolist())
        if k is None:
            serial[store.write(f"{n}. {f}", v.tolist())] = n
            continue
        mid, what = store.write_keyed(k, f"{n}. {f}", v.tolist())
        serial[mid] = n
        matched += what != "written"
        replaced += what == "replaced"
        if what == "written":
            about.setdefault(k.split(" | ")[0], []).append(mid)
    store.flush()
    print(f"  keyed {len(fs)} facts with {KEY_LLM} in {__import__('time').time() - t0:.0f} s", flush=True)
    return store, serial, matched, replaced, about


def build(name, fs, e, rewrite):
    """A store holding the facts in order; with rewrite, each new one goes through rewrite on
    surprise against the nearest stored fact. Returns (store, memory id -> serial, judge calls, rewrites)."""
    store = fresh_store(name)
    serial, emb, calls, rewrites = {}, {}, 0, 0
    for (n, f), v in zip(fs, e):
        if rewrite and serial:
            hit = store.recall(f, v.tolist(), k=1)
            if hit:
                mid = hit[0][0]
                if float(v @ emb[mid]) >= JUDGE_COS:
                    calls += 1
                    # the memory's text becomes the new fact's: it reads "n. fact" so the reader sees its serial
                    if store.rewrite_on_surprise(mid, f"{n}. {f}", v.tolist(), judge) == "rewritten":
                        rewrites += 1
                        serial[mid], emb[mid] = n, v
                        continue
        mid = store.write(f"{n}. {f}", v.tolist())
        serial[mid], emb[mid] = n, v
    store.flush()
    return store, serial, calls, rewrites


def listed_from(texts):
    out = []
    for t in texts:
        n, _, f = t.partition(". ")
        out.append((int(n), f))
    return sorted(out)


def mab(size="6k", kinds="sh,mh", systems="full,rag,varvo,varvo_rewrite", k="10"):
    data, k = rows(), int(k)
    report = {"model": MODEL, "llm": answer.LLM, "k": k, "runs": {}}
    built = {}  # single- and multi-hop share each size's facts, so one store serves both
    for kind in kinds.split(","):
        r = data[f"{kind}_{size}"]
        fs = facts(r["context"])
        e = embed([f for _, f in fs])
        qe = embed(list(r["questions"]), QUERY_PREFIX)
        for system in systems.split(","):
            base = "varvo_key" if system.startswith(("varvo_key_walk", "varvo_key_q")) else system.removesuffix("_iter")
            if base.startswith("varvo") and base not in built:
                make = build_keyed if base == "varvo_key" else lambda n, f, x: build(n, f, x, base == "varvo_rewrite")
                built[base] = make(f"mab-{size}-{base}", fs, e)
            prompts, walked_n = {}, {}
            if system.endswith("_iter"):
                out = {str(i): readout(built[base][0], q, k) for i, q in enumerate(r["questions"])}
            for i, (q, v) in enumerate(zip(r["questions"], qe)):
                if system.endswith("_iter"):
                    break
                if system == "full":
                    pick = fs
                elif system == "rag":
                    pick = sorted(fs[j] for j in np.argsort(-(e @ v))[:k])
                elif system == "varvo_key_walk":
                    hits = dict(listed_from(h[1] for h in built["varvo_key"][0].recall(q, v.tolist(), k=k)))
                    pick = walk(built["varvo_key"][0], built["varvo_key"][4], hits)
                elif system == "varvo_key_walk3":
                    # the walk, its facts kept only as far as they are close to the question: the five nearest
                    hits = dict(listed_from(h[1] for h in built["varvo_key"][0].recall(q, v.tolist(), k=k)))
                    walked = [x for x in walk(built["varvo_key"][0], built["varvo_key"][4], hits) if x[0] not in hits]
                    if walked:
                        we = embed([f for _, f in walked])
                        walked = sorted(walked[j] for j in np.argsort(-(we @ v))[:5])
                    prompts[str(i)] = prompt_two(sorted(hits.items()), walked, q)
                    continue
                elif system == "varvo_key_qwalk":
                    hits = dict(listed_from(h[1] for h in built["varvo_key"][0].recall(q, v.tolist(), k=k)))
                    walked = [x for x in qwalk(built["varvo_key"][0], built["varvo_key"][4], q) if x[0] not in hits]
                    prompts[str(i)] = prompt_two(sorted(hits.items()), walked, q)
                    continue
                elif system in ("varvo_key_qlib", "varvo_key_qlib4"):
                    hits = dict(listed_from(h[1] for h in built["varvo_key"][0].recall(q, v.tolist(), k=k)))
                    walked = sorted({int(n): t for n, t in (x[1].partition(". ")[::2] for x in built["varvo_key"][0].facts_named_in([q], 4 if system.endswith("4") else 3))}.items())
                    walked_n[str(i)] = len([x for x in walked if x[0] not in hits])
                    prompts[str(i)] = prompt_two(sorted(hits.items()), [x for x in walked if x[0] not in hits], q)
                    continue
                elif system == "varvo_key_walk2":
                    hits = dict(listed_from(h[1] for h in built["varvo_key"][0].recall(q, v.tolist(), k=k)))
                    walked = [x for x in walk(built["varvo_key"][0], built["varvo_key"][4], hits) if x[0] not in hits]
                    prompts[str(i)] = prompt_two(sorted(hits.items()), walked, q)
                    continue
                else:
                    pick = listed_from(h[1] for h in built[base][0].recall(q, v.tolist(), k=k))
                prompts[str(i)] = prompt(pick, q)
            if prompts:
                out = answer.run_batch(f"mab-{kind}-{size}-{system}", prompts, 300, "low")
            score = [right(out[str(i)], a) for i, a in enumerate(r["answers"])]
            # per question, for paired comparisons (kept out of git with the rest of bench/data)
            (FILE.parent / f"details_{kind}_{size}_{system}.json").write_text(json.dumps([
                {"question": q, "answers": list(a), "response": out[str(i)], "right": ok, "prompt": prompts.get(str(i)), **({"walked": walked_n[str(i)]} if walked_n else {})} for i, (q, a, ok) in enumerate(zip(r["questions"], r["answers"], score))
            ], indent=1))
            run = {"accuracy": round(sum(score) / len(score), 4), "questions": len(score), "facts": len(fs)}
            if base == "varvo_rewrite":
                run["judge_calls"], run["rewrites"] = built[base][2], built[base][3]
            if base == "varvo_key":
                run["key_matches"], run["replaced"] = built[base][2], built[base][3]
            report["runs"][f"{kind}_{size}_{system}"] = run
            print(kind, size, system, run, flush=True)
    for s, *_ in built.values():
        s.close()
    return report


def mab_chains(size="32k", system="varvo_key_qlib"):
    """Where the missed multi-hop questions of a run break (its details file): the answer in the
    prompt (the reader's miss), or not; and for those, whether exact links reach it, an oracle
    following whole subject names (a question's to its subjects' current keyed facts, theirs to the
    subjects they name) within 3 and 4 hops. Keys come from the model cache."""
    r = rows()[f"mh_{size}"]
    fs = facts(r["context"])
    e = embed([f for _, f in fs])
    qe = embed(list(r["questions"]), QUERY_PREFIX)
    store, _, _, _, about = build_keyed(f"mab-chains-{size}", fs, e)
    det = json.loads((FILE.parent / f"details_mh_{size}_{system}.json").read_text())
    cur = {s.lower(): [re.sub(r"^\d+\. ", "", t) for _, t, _ in store.facts_about(s)] for s in about}
    pat = {s: re.compile(r"(?<!\w)" + re.escape(s) + r"(?!\w)") for s in cur}
    named = functools.lru_cache(None)(lambda text: frozenset(s for s in cur if s in text.lower() and pat[s].search(text.lower())))

    def reach(q, hops):
        seen, frontier, got = set(), set(named(q)), []
        for _ in range(hops):
            nxt = set()
            for s in frontier - seen:
                seen.add(s)
                got += cur[s]
                for f in cur[s]:
                    nxt |= named(f)
            frontier = nxt
        return " ".join(got).lower()

    out = collections.Counter()
    for i, (q, v) in enumerate(zip(r["questions"], qe)):
        if det[i]["right"]:
            continue
        hops = 4 if system.endswith("4") else 3
        shown = " ".join(h[1] for h in store.recall(q, v.tolist(), k=10)) + " " + " ".join(x[1] for x in store.facts_named_in([q], hops))
        ans = [a.lower() for a in det[i]["answers"]]
        inprompt = any(a in shown.lower() for a in ans)
        out["missed"] += 1
        out["answer_in_prompt"] += inprompt
        out["links_reach_within_3"] += not inprompt and any(a in reach(q, 3) for a in ans)
        out["links_reach_within_4"] += not inprompt and any(a in reach(q, 4) for a in ans)
    store.close()
    return dict(out)
