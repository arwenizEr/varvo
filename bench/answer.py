"""Answer accuracy on LongMemEval-S: a memory system recalls, an LLM answers from what it recalled,
and an LLM judge scores the answer with LongMemEval's own judging prompts.

Systems:
  varvo  - every chat round written to a Varvo store; recall fuses meaning and keywords
  rag   - plain vector search over the same embeddings (exact cosine top k)
  full  - the whole chat history in the prompt (no memory system)

VARVO_LLM=mlx:<model> (for example mlx:mlx-community/Qwen2.5-7B-Instruct-4bit) runs the reader and
the judge on this machine instead, with MLX: free, greedy, one prompt at a time, each answer cached
in bench/data/llm_cache so a stopped run resumes.

The Anthropic key comes from ANTHROPIC_API_KEY or from the repo's .env (never printed). Requests
go through the Message Batches API. Every batch's real token use is appended to
bench/results/llm_spend.jsonl, and a batch whose estimated cost would take the total past
SPEND_CAP is refused before it is sent.
"""

import subprocess
import gc
import fcntl
import ast
import collections
import hashlib
import json
import os
import random
import time

import numpy as np

from retrieval import DATA, MODEL, QUERY_PREFIX, embed, fresh_store

ROOT = DATA.parent.parent
LME = DATA / "longmemeval"
LME_URL = "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_s_cleaned.json"
JUDGE_URL = "https://raw.githubusercontent.com/xiaowu0162/LongMemEval/main/src/evaluation/evaluate_qa.py"
# A free local model by default; a paid one also needs VARVO_PAID=yes.
LLM = os.environ.get("VARVO_LLM", "mlx:mlx-community/Qwen2.5-7B-Instruct-4bit")
LOCAL_MAX_TOKENS = int(os.environ.get("VARVO_LOCAL_MAX_TOKENS", "300"))  # a local reader thinks briefly
SPEND_CAP = float(os.environ.get("VARVO_SPEND_CAP", "10.0"))
LEDGER = ROOT / "bench/results/llm_spend.jsonl"
# Batch prices per million tokens (half the standard rate); prompts over 100K tokens cost more.
PRICE = {"in": 0.05, "out": 0.25, "in_long": 0.25, "out_long": 1.25}
CONTEXT_CHARS = 32_000  # what recalled memories may fill, about 8K tokens


def client():
    if not os.environ.get("ANTHROPIC_API_KEY"):
        env = ROOT / ".env"
        for line in env.read_text().splitlines() if env.exists() else []:
            k, _, v = line.partition("=")
            if k.strip() == "ANTHROPIC_API_KEY":
                os.environ["ANTHROPIC_API_KEY"] = v.strip()
    if os.environ.get("VARVO_PAID") != "yes":
        raise SystemExit(f"VARVO_LLM={LLM} is a paid model: benchmarks run on free local models (mlx:...)")
    import anthropic

    return anthropic.Anthropic()


def spent():
    return sum(json.loads(l)["cost"] for l in LEDGER.read_text().splitlines()) if LEDGER.exists() else 0.0


def cost(inp, out, long=False):
    p = PRICE
    return (inp * (p["in_long"] if long else p["in"]) + out * (p["out_long"] if long else p["out"])) / 1e6


_local = {}
_lock = None  # held by the one process allowed to run a local model
STOP = DATA / "STOP"  # create this file to end a run cleanly: a process killed during GPU work can keep its memory


def memory_free():
    """Percent of memory macOS counts as free (100 where it doesn't say)."""
    r = subprocess.run(["sysctl", "-n", "kern.memorystatus_level"], capture_output=True, text=True)
    return int(r.stdout) if r.returncode == 0 and r.stdout.strip().isdigit() else 100


def guard(loading=False):
    """Lets one process run a local model, refuses to load one without enough free memory, and ends the
    run when memory gets low."""
    global _lock
    if _lock is None:
        f = open(DATA / "model.lock", "w")
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            f.close()
            raise SystemExit("another benchmark is running a local model: wait for it")
        _lock = f
    free, least = memory_free(), 55 if loading else 10
    if free < least:
        raise SystemExit(f"only {free}% of memory is free, {least}% needed: stopped before the machine runs out")
    if STOP.exists():
        raise SystemExit(f"stopped by {STOP}")


def ask(prompt, max_tokens, model=None):
    """One prompt through the local MLX model (greedy), cached on disk by prompt. Returns
    (text, tokens read, tokens written); both 0 for a cached answer. The model's KV cache is kept
    for the prefix the next prompt shares, so a shared history (a conversation before each of its
    questions) is read once."""
    from mlx_lm import load, stream_generate
    from mlx_lm.models.cache import can_trim_prompt_cache, make_prompt_cache, trim_prompt_cache
    from mlx_lm.sample_utils import make_sampler

    name = (model or LLM).split(":", 1)[1]
    cache = DATA / "llm_cache" / hashlib.sha256(name.encode()).hexdigest()[:12]
    f = cache / (hashlib.sha256(f"{max_tokens}\0{prompt}".encode()).hexdigest() + ".txt")
    if f.exists() and os.environ.get("VARVO_LLM_CACHE") != "off":  # off: answer afresh, to time it
        return f.read_text(), 0, 0  # a cached answer loads no model
    if name not in _local:
        import mlx.core as mx
        _local.clear()  # one model in memory
        gc.collect()
        mx.clear_cache()
        guard(loading=True)
        mx.set_cache_limit(1 << 30)
        mx.set_memory_limit(10 << 30)
        repo, _, adapter = name.partition("@")  # "repo@adapter folder": a fine-tuned model
        m, tok = load(repo, adapter_path=adapter or None)
        cache.mkdir(parents=True, exist_ok=True)
        _local[name] = {"m": m, "tok": tok, "kv": make_prompt_cache(m), "tokens": []}
    st = _local[name]
    guard()
    tok = st["tok"]
    ids = tok.encode(tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True, tokenize=False, enable_thinking=False))
    same = 0
    if can_trim_prompt_cache(st["kv"]):  # reuse the work on the prompt's shared start
        while same < min(len(ids) - 1, len(st["tokens"])) and ids[same] == st["tokens"][same]:
            same += 1
        trim_prompt_cache(st["kv"], st["kv"][0].offset - same)
    else:  # a model whose attention keeps a state that can't be rewound (Qwen3.5): a fresh cache
        st["kv"] = make_prompt_cache(st["m"])
    text, made = "", []
    for r in stream_generate(st["m"], tok, ids[same:], max_tokens=max_tokens, sampler=make_sampler(temp=0.0), prompt_cache=st["kv"]):
        text += r.text
        made.append(r.token)
    st["tokens"] = (ids + made)[: st["kv"][0].offset] if can_trim_prompt_cache(st["kv"]) else []
    f.write_text(text)
    return text, len(ids) - same, len(made)


def run_local(label, prompts, max_tokens):
    """{custom_id: prompt} through `ask`, sorted so shared prefixes come together; the ledger gets
    tokens and time."""
    out, usage, t0 = {}, [0, 0, 0], time.time()
    for n, (k, p) in enumerate(sorted(prompts.items(), key=lambda kv: kv[1])):
        out[k], read, wrote = ask(p, max_tokens)
        usage = [usage[0] + read, usage[1] + wrote, usage[2] + (read > 0)]
        if usage[2] and n % 25 == 24:
            print(f"  {label}: {n + 1}/{len(prompts)}, {time.time() - t0:.0f} s", flush=True)
    LEDGER.parent.mkdir(exist_ok=True)
    with LEDGER.open("a") as f:
        f.write(json.dumps({"label": label, "batch": LLM, "requests": len(prompts), "generated": usage[2], "input_tokens": usage[0], "output_tokens": usage[1], "seconds": round(time.time() - t0), "cost": 0.0}) + "\n")
    print(f"  {label} done: {usage[2]} generated, {usage[0]} in, {usage[1]} out tokens, {time.time() - t0:.0f} s, $0", flush=True)
    return out


def run_batch(label, prompts, max_tokens, effort):
    """Sends {custom_id: prompt} as one batch and returns {custom_id: text}. Refuses to go over the cap."""
    if LLM.startswith("mlx:"):
        return run_local(label, prompts, min(max_tokens, LOCAL_MAX_TOKENS))
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request

    est = sum(cost(len(p) / 3.5, max_tokens / 2, len(p) / 3.5 > 100_000) for p in prompts.values())
    if spent() + est > SPEND_CAP:
        raise SystemExit(f"{label}: estimated ${est:.3f} would pass the ${SPEND_CAP} cap (spent ${spent():.3f})")
    c = client()
    batch = c.messages.batches.create(
        requests=[
            Request(custom_id=k, params=MessageCreateParamsNonStreaming(model=LLM, max_tokens=max_tokens, output_config={"effort": effort}, messages=[{"role": "user", "content": p}]))
            for k, p in prompts.items()
        ]
    )
    print(f"{label}: batch {batch.id}, {len(prompts)} requests, estimated ${est:.3f}", flush=True)
    while (b := c.messages.batches.retrieve(batch.id)).processing_status != "ended":
        time.sleep(15)
    out, usage = {}, [0, 0, 0.0]
    for r in c.messages.batches.results(batch.id):
        if r.result.type != "succeeded":
            print(f"  {r.custom_id}: {r.result.type}")
            continue
        m = r.result.message
        if m.stop_reason == "refusal":
            print(f"  {r.custom_id}: refused")
        out[r.custom_id] = next((x.text for x in m.content if x.type == "text"), "")
        u = m.usage
        usage[0] += u.input_tokens
        usage[1] += u.output_tokens
        usage[2] += cost(u.input_tokens, u.output_tokens, u.input_tokens > 100_000)
    LEDGER.parent.mkdir(exist_ok=True)
    with LEDGER.open("a") as f:
        f.write(json.dumps({"label": label, "batch": batch.id, "requests": len(prompts), "input_tokens": usage[0], "output_tokens": usage[1], "cost": round(usage[2], 5)}) + "\n")
    print(f"  done: {usage[0]} in, {usage[1]} out tokens, ${usage[2]:.4f}; total spent ${spent():.4f}", flush=True)
    return out


def dataset():
    path = LME / "longmemeval_s_cleaned.json"
    if not path.exists():
        import urllib.request

        LME.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(LME_URL, path)
    return json.loads(path.read_text())


def judge_prompt():
    """LongMemEval's own `get_anscheck_prompt` (MIT), loaded from their script, not copied here."""
    path = LME / "evaluate_qa.py"
    if not path.exists():
        import urllib.request

        urllib.request.urlretrieve(JUDGE_URL, path)
    tree = ast.parse(path.read_text())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "get_anscheck_prompt")
    scope = {}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(path), "exec"), scope)
    return scope["get_anscheck_prompt"]


def sample(data, n, seed=0):
    """n questions spread evenly over the question types (all of them when n >= len)."""
    if n >= len(data):
        return data
    by = collections.defaultdict(list)
    for x in data:
        by[x["question_type"]].append(x)
    rng, out = random.Random(seed), []
    for xs in by.values():
        rng.shuffle(xs)
    while len(out) < n:
        for t in sorted(by):
            if by[t] and len(out) < n:
                out.append(by[t].pop())
    return out


def rounds(x):
    """A question's chat history as rounds (a user turn with the reply after it), each dated."""
    out = []
    for sid, date, sess in zip(x["haystack_session_ids"], x["haystack_dates"], x["haystack_sessions"]):
        i = 0
        while i < len(sess):
            turns = [sess[i]] + ([sess[i + 1]] if i + 1 < len(sess) and sess[i]["role"] == "user" and sess[i + 1]["role"] == "assistant" else [])
            out.append((sid, f"[{date}] " + "\n".join(f"{t['role']}: {t['content']}" for t in turns)))
            i += len(turns)
    return out


_emb, _new = None, 0
EMB = LME / "round_embeddings.npz"


def embeddings(texts):
    """bge-small embeddings, cached by text across questions (their histories overlap a lot)."""
    global _emb, _new
    if _emb is None:
        _emb = dict(np.load(EMB)) if EMB.exists() else {}
    key = [hashlib.sha1(t.encode()).hexdigest() for t in texts]
    todo = [(k, t) for k, t in dict(zip(key, texts)).items() if k not in _emb]
    if todo:
        for k, v in zip([k for k, _ in todo], embed([t for _, t in todo])):
            _emb[k] = v
        _new += len(todo)
        if _new >= 20_000:  # rewriting the whole cache per question was the slow part
            save_embeddings()
    return np.stack([_emb[k] for k in key])


def save_embeddings():
    global _new
    if _new:
        np.savez(EMB, **_emb)
        _new = 0


def context(hits):
    out, n = [], 0
    for t in hits:
        if n + len(t) > CONTEXT_CHARS:
            break
        out.append(t)
        n += len(t)
    return "\n\n".join(out)


def recall(system, x, k):
    """The recalled chat rounds (best first) and the session ids they came from."""
    rs = rounds(x)
    texts = [t for _, t in rs]
    if system == "full":
        return "\n\n".join(f"### Session {i + 1} [{d}]\n" + "\n".join(f"{t['role']}: {t['content']}" for t in s) for i, (d, s) in enumerate(zip(x["haystack_dates"], x["haystack_sessions"]))), set(x["haystack_session_ids"])
    e = embeddings(texts)
    q = embed([x["question"]], QUERY_PREFIX)[0]
    if system == "rag":
        top = np.argsort(-(e @ q))[:k]
    else:
        store = fresh_store(f"lme-{x['question_id']}")
        ids = store.write_many(texts, e.tolist())
        pos = {i: n for n, i in enumerate(ids)}
        top = [pos[h[0]] for h in store.recall(x["question"], q.tolist(), k=k)]
        store.close()
    picked = [texts[i] for i in top]
    return context(picked), {rs[i][0] for i in top}


def reader_prompt(x, ctx):
    return (
        "Below are excerpts from your past chats with the user, each marked with its date.\n\n"
        f"{ctx}\n\n"
        f"Current date: {x['question_date']}\n"
        f"Question: {x['question']}\n\n"
        "Answer from the chats above. Work out the relevant facts first, then give a short final answer. "
        "If the chats do not contain the answer, say you don't know."
    )


def longmemeval(systems="varvo,rag", n="20", k="20"):
    return evaluate("lme", sample(dataset(), int(n)), systems, int(k))


LOCOMO_CATS = {1: "multi-hop", 2: "temporal", 3: "open-domain", 4: "single-hop"}


def locomo_questions():
    """LoCoMo's questions in LongMemEval's shape, so the same loop runs them. Category 5
    (adversarial) is left out, as most published LoCoMo results do."""
    out = []
    for n, s in enumerate(json.loads((DATA / "locomo10.json").read_text())):
        c = s["conversation"]
        keys = sorted((k for k in c if k.startswith("session_") and isinstance(c[k], list)), key=lambda k: int(k.split("_")[1]))
        sessions = [[{"role": t["speaker"], "content": t["text"]} for t in c[k]] for k in keys]
        for i, qa in enumerate(q for q in s["qa"] if q.get("category") in LOCOMO_CATS):
            evidence = {f"session_{e.strip()[1:].split(':')[0]}" for x in qa.get("evidence", []) for e in x.split(";") if e.strip().startswith("D")}
            out.append({
                "question_id": f"locomo{n}-{i}",
                "question_type": LOCOMO_CATS[qa["category"]],
                "judge_type": "temporal-reasoning" if qa["category"] == 2 else "multi-session",
                "question": qa["question"],
                "answer": str(qa["answer"]),
                "question_date": c[f"{keys[-1]}_date_time"],
                "haystack_session_ids": keys,
                "haystack_dates": [c[f"{k}_date_time"] for k in keys],
                "haystack_sessions": sessions,
                "answer_session_ids": sorted(evidence & set(keys)),
            })
    return out


def locomo_qa(systems="varvo,rag", n="2000", k="20"):
    return evaluate("locomo", sample(locomo_questions(), int(n)), systems, int(k))


def evaluate(name, qs, systems, k):
    check = judge_prompt()
    report = {"model": MODEL, "llm": LLM, "questions": len(qs), "k": k, "systems": {}}
    for system in systems.split(","):
        ctx, found = {}, []
        for x in qs:
            c, sessions = recall(system, x, k)
            ctx[x["question_id"]] = c
            if x["answer_session_ids"]:
                found.append(len(sessions & set(x["answer_session_ids"])) / len(x["answer_session_ids"]))
        save_embeddings()
        answers = run_batch(f"{name}-{system}-answer-{len(qs)}", {x["question_id"]: reader_prompt(x, ctx[x["question_id"]]) for x in qs}, 4000, "medium")
        verdicts = run_batch(
            f"{name}-{system}-judge-{len(qs)}",
            {x["question_id"]: check(x.get("judge_type", x["question_type"]), x["question"], x["answer"], answers.get(x["question_id"], ""), abstention="_abs" in x["question_id"]) for x in qs},
            1000,
            "low",
        )
        right = {x["question_id"]: "yes" in verdicts.get(x["question_id"], "").lower() for x in qs}
        # per question, for reading the misses (kept out of git with the rest of bench/data)
        (LME / f"details_{name}_{system}_{len(qs)}.json").write_text(json.dumps([
            {"id": x["question_id"], "type": x["question_type"], "question": x["question"], "answer": x["answer"], "response": answers.get(x["question_id"], ""), "right": right[x["question_id"]]}
            for x in qs
        ], indent=1))
        by_type = collections.defaultdict(list)
        for x in qs:
            by_type[x["question_type"]].append(right[x["question_id"]])
        report["systems"][system] = {
            "accuracy": round(sum(right.values()) / len(qs), 4),
            "by_type": {t: round(sum(v) / len(v), 4) for t, v in sorted(by_type.items())},
            "answer_sessions_recalled": round(float(np.mean(found)), 4) if found else None,
            "context_chars_mean": round(float(np.mean([len(c) for c in ctx.values()]))),
        }
        print(system, report["systems"][system], flush=True)
    report["spent_total_usd"] = round(spent(), 4)
    return report
