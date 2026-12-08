"""A memory's KV cache kept and joined (SPEC #184, "Context and the model's KV cache"): each recalled
fact's keys and values are computed once, after the prompt's fixed start, and saved; a question's
context is then loaded and joined instead of read again. MemoryAgentBench FactConsolidation (the 10
facts plain vector search finds), answered by the local 7B, three ways:

  full  - the whole prompt read at once (the usual way)
  kv16  - each fact's KV computed apart, saved at 16 bits, re-rotated to its place and joined
  kv4   - the same, saved at 4 bits (groups of 64)
  kv16+8 - kv16, each fact's first 8 tokens read again against everything before it (as EPIC does)

The same tokens in each, so only the facts not attending to each other (and the 4 bits) differ.
Time to the first token counts loading the facts' KV from disk. Facts computed for one question are
reused by the next. Qwen3.5's linear-attention layers keep a state that can't be joined: Qwen2.5 only.

kinds "lme" asks LongMemEval-S instead: the k chat rounds plain vector search finds (hundreds of
tokens each, as many as fill the reader's context), the reply judged by LongMemEval's own check
prompt asked of the same local model.

    python3 bench/run.py kv_reuse [kinds] [n] [k] [modes]
"""
import hashlib
import os
import shutil
import time

import numpy as np

import answer
from mab import facts, prompt, right, rows
from retrieval import DATA, QUERY_PREFIX, embed

KV = DATA / "kv_reuse"


def rerotate(keys, delta, base, dims):
    """Keys already rotated by RoPE for their positions, rotated on by `delta` positions each:
    rotations compose, so this is what they would be `delta` places later."""
    import mlx.core as mx

    if delta == 0:
        return keys
    b, h, n, d = keys.shape
    k = mx.fast.rope(keys.reshape(b, h, n, 1, d), dims, traditional=False, base=base, scale=1.0, offset=delta)
    return k.reshape(b, h, n, d)


def kv_reuse(kinds="sh,mh", n="100", k="10", modes="full,kv16,kv4"):
    import mlx.core as mx
    from mlx_lm import load, stream_generate
    from mlx_lm.models.cache import make_prompt_cache
    from mlx_lm.sample_utils import make_sampler

    name = answer.LLM.split(":", 1)[1]
    assert "Qwen2.5" in name, "joined KV needs full attention in every layer (Qwen2.5)"
    answer.guard(loading=True)
    mx.set_cache_limit(1 << 30)
    mx.set_memory_limit(10 << 30)
    model, tok = load(name)
    args = model.args
    base, dims = args.rope_theta, args.hidden_size // args.num_attention_heads
    store = KV / hashlib.sha256(name.encode()).hexdigest()[:12]
    shutil.rmtree(store, ignore_errors=True)  # a fresh run measures its own writes
    store.mkdir(parents=True)

    def run(ids, cache):
        model(mx.array(ids)[None], cache=cache)
        mx.eval([c.keys_and_values() for c in cache])

    def generate(ids, cache, t0, long):
        text, first = "", None
        for r in stream_generate(model, tok, ids, max_tokens=600 if long else 300, sampler=make_sampler(temp=0.0), prompt_cache=cache):
            first = first or time.perf_counter() - t0
            text += r.text
        return text, first

    def chat(p):
        return tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True, tokenize=False)

    def pieces(p, mems):
        """The templated prompt cut into its fixed start, one piece per memory (with the separator
        after it), and the rest."""
        s, at = chat(p), []
        for m in mems:  # searched from the end of the one before: a round can be picked twice
            at.append(s.index(m, at[-1] + len(mems[len(at) - 1]) if at else 0))
        end = at[-1] + len(mems[-1])
        return s[: at[0]], [s[a:b] for a, b in zip(at, at[1:] + [end])], s[end:]

    def say(p, max_tokens):
        return "".join(r.text for r in stream_generate(model, tok, chat(p), max_tokens=max_tokens, sampler=make_sampler(temp=0.0)))

    def questions(kind, n, k):
        """(prompt, the recalled memories in prompt order, a scorer for the reply) per question."""
        if kind == "lme":  # LongMemEval-S: whole chat rounds, hundreds of tokens each
            check = answer.judge_prompt()
            for x in answer.sample(answer.dataset(), n):
                rs = [t for _, t in answer.rounds(x)]
                q = embed([x["question"]], QUERY_PREFIX)[0]
                picked = [rs[j] for j in np.argsort(-(answer.embeddings(rs) @ q))[:k]]
                ctx = answer.context(picked)
                mems = picked[: next(j for j in range(len(picked) + 1) if "\n\n".join(picked[:j]) == ctx)]
                p = check(x["question_type"], x["question"], x["answer"], "{}", abstention="_abs" in x["question_id"])
                yield answer.reader_prompt(x, ctx), mems, lambda t, p=p: "yes" in say(p.replace("{}", t), 10).lower()
            answer.save_embeddings()
            return
        r = data[f"{kind}_6k"]
        fs = facts(r["context"])
        e = embed([f for _, f in fs])
        for i, (q, v) in enumerate(zip(list(r["questions"])[:n], embed(list(r["questions"])[:n], QUERY_PREFIX))):
            pick = sorted(fs[j] for j in np.argsort(-(e @ v))[:k])
            yield prompt(pick, q), [f"{a}. {b}" for a, b in pick], lambda t, i=i: right(t, r["answers"][i])

    head_kv = {}  # the fixed start's KV, the same for every question

    def fact_kv(text, start, bits):
        """The fact's KV at positions from `start`, computed once after the fixed start and saved."""
        f = store / f"{hashlib.sha256((head_kv['text'] + text).encode()).hexdigest()}_{bits}.safetensors"
        if not f.exists():
            c = make_prompt_cache(model)
            for c_, (hk, hv) in zip(c, head_kv["kv"]):
                c_.state = (hk, hv, hk.shape[2])
            run(tok.encode(text, add_special_tokens=False), c)
            out = {}
            for i, c_ in enumerate(c):
                ks, vs = (x[..., start:, :] for x in c_.keys_and_values())
                for nm, x in (("k", ks), ("v", vs)):
                    if bits == 16:
                        out[f"{i}{nm}"] = x
                    else:
                        q, sc, bi = mx.quantize(x, group_size=64, bits=bits)
                        out[f"{i}{nm}q"], out[f"{i}{nm}s"], out[f"{i}{nm}b"] = q, sc, bi
            mx.save_safetensors(str(f), out)
        d = mx.load(str(f))
        layers = []
        for i in range(len(model.layers)):
            if bits == 16:
                layers.append((d[f"{i}k"], d[f"{i}v"]))
            else:
                layers.append(tuple(mx.dequantize(d[f"{i}{nm}q"], d[f"{i}{nm}s"], d[f"{i}{nm}b"], group_size=64, bits=bits).astype(head_kv["kv"][0][0].dtype) for nm in "kv"))
        return layers

    data = rows() if kinds != "lme" else None
    report = {"llm": answer.LLM, "k": int(k), "runs": {}}
    for kind in kinds.split(","):
        long = kind == "lme"
        head_kv.clear()  # each dataset's prompt starts differently
        res = {m: {"right": [], "first_token_s": []} for m in modes.split(",")}
        tokens = []
        for i, (p, mems, score) in enumerate(questions(kind, int(n), int(k))):
            answer.guard()
            head, lines, tail = pieces(p, mems)
            h_ids = tok.encode(head, add_special_tokens=False)
            l_ids = [tok.encode(x, add_special_tokens=False) for x in lines]
            t_ids = tok.encode(tail, add_special_tokens=False)
            if "ids" not in head_kv:
                c = make_prompt_cache(model)
                run(h_ids, c)
                head_kv.update(text=head, ids=h_ids, kv=[x.keys_and_values() for x in c])
            assert h_ids == head_kv["ids"]
            tokens += [len(x) for x in l_ids]
            # full: every token read together
            c = make_prompt_cache(model)
            t0 = time.perf_counter()
            run(h_ids + sum(l_ids, []), c)
            text, first = generate(t_ids, c, t0, long)
            res["full"]["right"].append(score(text))
            res["full"]["first_token_s"].append(first)
            for m in res:
                if m == "full":
                    continue
                bits, _, again = m[2:].partition("+")
                bits, again = int(bits), int(again or 0)
                for x in lines:  # computed and saved before the clock: a store keeps them ahead
                    fact_kv(x, len(h_ids), bits)
                mx.clear_cache()
                t0 = time.perf_counter()
                c = make_prompt_cache(model)
                for c_, (hk, hv) in zip(c, head_kv["kv"]):
                    c_.state = (hk, hv, hk.shape[2])
                pos = len(h_ids)
                for x, ids in zip(lines, l_ids):
                    a = min(again, len(ids))  # "kv16+8": a fact's first 8 tokens read again against all before it (EPIC)
                    if a:
                        run(ids[:a], c)
                    for c_, (fk, fv) in zip(c, fact_kv(x, len(h_ids), bits)):
                        if a < len(ids):
                            ck, cv = c_.keys_and_values()
                            nk = mx.concatenate([ck, rerotate(fk[..., a:, :], pos - len(h_ids), base, dims)], axis=2)
                            c_.state = (nk, mx.concatenate([cv, fv[..., a:, :]], axis=2), nk.shape[2])
                    pos += len(ids)
                text, first = generate(t_ids, c, t0, long)
                res[m]["right"].append(score(text))
                res[m]["first_token_s"].append(first)
            if (i + 1) % 10 == 0:
                print(f"  {kind} {i + 1}", {m: sum(x["right"]) for m, x in res.items()}, flush=True)
        files = list(store.glob("*.safetensors"))
        for m, x in res.items():
            run_ = {"accuracy": round(sum(x["right"]) / len(x["right"]), 4), "questions": len(x["right"]),
                    "first_token_s_median": round(float(np.median(x["first_token_s"])), 3),
                    "tokens_per_memory_mean": round(float(np.mean(tokens)))}
            if m != "full":
                both = [a != b for a, b in zip(x["right"], res["full"]["right"])]
                run_["differs_from_full"] = sum(both)
                run_["better_than_full"] = sum(a and not b for a, b in zip(x["right"], res["full"]["right"]))
                bits = m[2:].partition("+")[0]
                fb = [os.path.getsize(f) for f in files if f.stem.endswith(f"_{bits}")]
                run_["facts_saved"], run_["bytes_per_fact"] = len(fb), int(np.mean(fb)) if fb else 0
            report["runs"][f"{kind}_{m}" if long else f"{kind}_6k_{m}"] = run_
            print(kind, m, run_, flush=True)
    shutil.rmtree(store)  # gigabytes of KV: nothing kept after the run
    return report


def kv_budget(k="10", budgets_mb="0,100,300,1000,3000", again="128", bytes_per_token="16120"):
    """Which memories' KV to keep within a disk budget, on a real stream of recalls: each LoCoMo
    conversation's questions in order, the k rounds plain vector search finds for each. No model is
    run: a recalled round whose KV is kept costs its first `again` tokens read again, any other its
    every token (the long-memory measurement above found 128 enough). Kept KV is evicted by one of:
    lru (least recently recalled), lfu (fewest recalls) or actr (ACT-R base level over the past
    recalls on the question clock, decay 0.5, as Varvo's strength). bytes_per_token: Qwen2.5-7B's KV
    at 4 bits (7.5 MB for 467 tokens)."""
    import math

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("mlx-community/Qwen2.5-7B-Instruct-4bit")
    by_conv = {}
    for x in answer.locomo_questions():
        by_conv.setdefault(x["question_id"].split("-")[0], []).append(x)
    streams = []  # per conversation: per question, the recalled rounds as (text hash, tokens)
    for qs in by_conv.values():
        rs = [t for _, t in answer.rounds(qs[0])]
        e = answer.embeddings(rs)
        n = [len(tok.encode(t)) for t in rs]
        q = embed([x["question"] for x in qs], QUERY_PREFIX)
        streams.append([[(j, n[j]) for j in np.argsort(-(e @ v))[: int(k)]] for v in q])
    answer.save_embeddings()

    def score(policy, hist, now):
        if policy == "lru":
            return hist[-1]
        if policy == "lfu":
            return (len(hist), hist[-1])
        return math.log(sum((now - t + 1) ** -0.5 for t in hist))

    a, bpt, report = int(again), int(bytes_per_token), {"k": int(k), "again": int(again), "bytes_per_token": int(bytes_per_token), "conversations": len(streams), "questions": sum(map(len, streams)), "runs": {}}
    for mb in map(int, budgets_mb.split(",")):
        for policy in ("lru", "lfu", "actr") if mb else ("none",):
            total = computed = hits = rounds_ = 0
            for stream in streams:
                kept, hist, used, size = set(), {}, 0, dict(x for r in stream for x in r)
                for now, recalled in enumerate(stream):
                    for j, n in recalled:
                        total += n
                        rounds_ += 1
                        if j in kept:
                            hits += 1
                            computed += min(a, n)
                        else:
                            computed += n
                        hist.setdefault(j, []).append(now)
                    now_ids = {i for i, _ in recalled}
                    for j, n in recalled:  # computed now: kept if it fits, evicting the weakest not in use
                        if j in kept or not mb:
                            continue
                        while used + n * bpt > mb << 20:
                            out = [i for i in kept if i not in now_ids]
                            if not out:
                                break
                            w = min(out, key=lambda i: score(policy, hist[i], now))
                            kept.discard(w)
                            used -= size[w] * bpt
                        if used + n * bpt <= mb << 20:
                            kept.add(j)
                            used += n * bpt
            report["runs"][f"{mb}MB_{policy}"] = {"round_hits": round(hits / rounds_, 4), "tokens_computed": round(computed / total, 4)}
            print(mb, policy, report["runs"][f"{mb}MB_{policy}"], flush=True)
    return report
