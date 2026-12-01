"""What each way of giving a model its memory costs, counted in tokens and seconds on a free local
model, never in money: the whole history in the prompt, plain vector search, and Varvo's recall, on
LoCoMo questions with the same reader and judge.

  count  - each prompt's tokens through the reader's own tokenizer and chat template, and the KV-cache
           memory they take in that model (varvo.kv), for every question; CPU only
  answer - accuracy (bench/answer.py's evaluate, judged by the same local model), and the time to
           answer `timed` questions afresh (no answer cache, but a shared prompt start reused, as a
           model server would)
    python3 bench/run.py tokens count 200 20
"""
import json
import os
import pathlib
import time

import numpy as np

import answer
from varvo.kv import bytes_per_token

SYSTEMS = ("full", "rag", "varvo")


def _reader():
    from huggingface_hub import try_to_load_from_cache
    from transformers import AutoTokenizer
    path = pathlib.Path(try_to_load_from_cache(answer.LLM.split(":", 1)[1], "config.json")).parent  # the reader's own files
    return AutoTokenizer.from_pretrained(path), json.loads((path / "config.json").read_text())


def tokens(stage="count", n="200", k="20", timed="40"):
    qs = answer.sample(answer.locomo_questions(), int(n))
    out = {"llm": answer.LLM, "questions": len(qs), "k": int(k), "systems": {}}
    if stage == "count":
        tok, config = _reader()
        per_token = bytes_per_token(config)
        out["kv_bytes_per_token"] = per_token
        for system in SYSTEMS:
            counts = []
            for x in qs:
                p = answer.reader_prompt(x, answer.recall(system, x, int(k))[0])
                counts.append(len(tok.encode(tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True, tokenize=False), add_special_tokens=False)))
            c = np.array(counts)
            out["systems"][system] = {"prompt_tokens_mean": round(float(c.mean())), "prompt_tokens_max": int(c.max()), "kv_mb_mean": round(float(c.mean()) * per_token / 1e6, 1)}
            print(system, out["systems"][system], flush=True)
        return out
    acc = answer.evaluate("locomo", qs, ",".join(SYSTEMS), int(k))
    os.environ["VARVO_LLM_CACHE"] = "off"
    some = qs[: int(timed)]
    for system in SYSTEMS:
        prompts = {x["question_id"]: answer.reader_prompt(x, answer.recall(system, x, int(k))[0]) for x in some}
        t = time.time()
        answer.run_local(f"tokens-{system}-timed", prompts, answer.LOCAL_MAX_TOKENS)
        out["systems"][system] = acc["systems"][system] | {"seconds_per_question": round((time.time() - t) / len(some), 2)}
        print(system, out["systems"][system], flush=True)
    return out
