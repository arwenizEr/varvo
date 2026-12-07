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

    def generate(ids, cache, t0):
        text, first = "", None
        for r in stream_generate(model, tok, ids, max_tokens=300, sampler=make_sampler(temp=0.0), prompt_cache=cache):
            first = first or time.perf_counter() - t0
            text += r.text
        return text, first

    def pieces(p):
        """The templated prompt cut into its fixed start, one piece per fact line, and the rest."""
        s = tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True, tokenize=False)
        lines = s.split("\n")
        first = next(i for i, x in enumerate(lines) if x[:1].isdigit())
        last = max(i for i, x in enumerate(lines) if x[:1].isdigit() and ". " in x)
        head = "\n".join(lines[:first]) + "\n"
        tail = "\n" + "\n".join(lines[last + 1 :])
        return head, [x + ("\n" if i < last else "") for i, x in enumerate(lines[first : last + 1], first)], tail

    head_kv = {}  # the fixed start's KV, the same for every question

    def fact_kv(text, start, bits):
        """The fact's KV at positions from `start`, computed once after the fixed start and saved."""
        f = store / f"{hashlib.sha256(text.encode()).hexdigest()}_{bits}.safetensors"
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

    data = rows()
    report = {"llm": answer.LLM, "k": int(k), "runs": {}}
    for kind in kinds.split(","):
        r = data[f"{kind}_6k"]
        fs = facts(r["context"])
        e = embed([f for _, f in fs])
        qs = list(r["questions"])[: int(n)]
        qe = embed(qs, QUERY_PREFIX)
        res = {m: {"right": [], "first_token_s": []} for m in modes.split(",")}
        for i, (q, v) in enumerate(zip(qs, qe)):
            answer.guard()
            pick = sorted(fs[j] for j in np.argsort(-(e @ v))[: int(k)])
            head, lines, tail = pieces(prompt(pick, q))
            h_ids = tok.encode(head, add_special_tokens=False)
            l_ids = [tok.encode(x, add_special_tokens=False) for x in lines]
            t_ids = tok.encode(tail, add_special_tokens=False)
            if "ids" not in head_kv:
                c = make_prompt_cache(model)
                run(h_ids, c)
                head_kv.update(ids=h_ids, kv=[x.keys_and_values() for x in c])
            assert h_ids == head_kv["ids"]
            # full: every token read together
            c = make_prompt_cache(model)
            t0 = time.perf_counter()
            run(h_ids + sum(l_ids, []), c)
            text, first = generate(t_ids, c, t0)
            res["full"]["right"].append(right(text, r["answers"][i]))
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
                text, first = generate(t_ids, c, t0)
                res[m]["right"].append(right(text, r["answers"][i]))
                res[m]["first_token_s"].append(first)
            if (i + 1) % 10 == 0:
                print(f"  {kind} {i + 1}/{len(qs)}", {m: sum(x["right"]) for m, x in res.items()}, flush=True)
        files = list(store.glob("*.safetensors"))
        for m, x in res.items():
            run_ = {"accuracy": round(sum(x["right"]) / len(qs), 4), "questions": len(qs),
                    "first_token_s_median": round(float(np.median(x["first_token_s"])), 3)}
            if m != "full":
                both = [a != b for a, b in zip(x["right"], res["full"]["right"])]
                run_["differs_from_full"] = sum(both)
                run_["better_than_full"] = sum(a and not b for a, b in zip(x["right"], res["full"]["right"]))
                bits = m[2:].partition("+")[0]
                fb = [os.path.getsize(f) for f in files if f.stem.endswith(f"_{bits}")]
                run_["facts_saved"], run_["bytes_per_fact"] = len(fb), int(np.mean(fb)) if fb else 0
            report["runs"][f"{kind}_6k_{m}"] = run_
            print(kind, m, run_, flush=True)
    shutil.rmtree(store)  # gigabytes of KV: nothing kept after the run
    return report
