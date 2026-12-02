"""Training data for a small keyer (ROADMAP, "Keys from a model trained for it"), made apart from every
benchmark: a strong free local model writes facts about things that change, in many domains and
languages, each with its key, and later facts that restate one with a new value and other words, with
the held key they restate. Written as chat examples in the library's own prompts (varvo.facts), split
into train and valid, for mlx_lm's LoRA trainer.
    VARVO_LLM=mlx:mlx-community/Qwen3.5-9B-4bit python3 bench/run.py keyer_data 120
"""
import json
import random

import answer
from retrieval import DATA
from varvo.facts import KEY_PROMPT, RESOLVE_PROMPT, key_from_reply

OUT = DATA / "keyer"
DOMAINS = ["a person's home and family", "a person's work and employer", "a software project", "a company",
           "a city or country", "a sports team or athlete", "a book, film or song", "a person's health and habits",
           "a person's preferences and tastes", "a device or vehicle", "money, prices and accounts",
           "an event, trip or appointment", "a school or university", "an organisation's leaders",
           "a recipe or product", "a scientific or historical topic"]
LANGUAGES = ["English", "English", "English", "German", "Spanish", "French", "Portuguese", "Italian", "Dutch"]
ASK = (
    "Write 8 short facts in {lang} about {domain}, each about something that can change, each a single "
    "sentence with one value (a name, place, number, date or choice). Vary the subjects and the wording. "
    "For each, give its key 'subject | property' in {lang} (the subject as the fact names it, the property "
    "without the value); a later fact in {lang} that gives the same subject and property a new value but "
    "words the property differently, with the key it would get on its own; and a fact about the same subject "
    "but another property, with its key. Reply only with JSON lines: "
    '{{"fact": "...", "key": "...", "later": "...", "later_key": "...", "other": "...", "other_key": "..."}}'
)


def keyer_data(prompts="120", seed="0"):
    rng = random.Random(int(seed))
    rows = []
    jobs = {str(i): ASK.format(lang=rng.choice(LANGUAGES), domain=rng.choice(DOMAINS)) for i in range(int(prompts))}
    for reply in answer.run_local("keyer-data", jobs, 1200).values():
        for line in reply.splitlines():
            try:
                r = json.loads(line.strip().strip(","))
            except ValueError:
                continue
            if isinstance(r, dict) and all(key_from_reply(str(r.get(k, ""))) for k in ("key", "later_key", "other_key")) and r.get("fact") and r.get("later") and r.get("other"):
                rows.append(r)
    import pyarrow.parquet as pq
    import re
    held_out = {f for r in pq.read_table(DATA / "memoryagentbench" / "Conflict_Resolution.parquet").to_pylist() for f in re.findall(r"^\d+\. (.*)$", r["context"], re.M)}

    def clean(key):  # no value in the key, and a property that says more than the subject
        subject, _, prop = key.partition(" | ")
        return not any(c.isdigit() for c in prop) and prop.lower() != subject.lower()

    rows = [r for r in rows if not {r["fact"], r["later"], r["other"]} & held_out and all(clean(key_from_reply(r[k])) for k in ("key", "later_key", "other_key"))]
    examples = []
    for r in rows:
        examples.append([KEY_PROMPT.format(fact=r["fact"]), key_from_reply(r["key"])])
        examples.append([KEY_PROMPT.format(fact=r["other"]), key_from_reply(r["other_key"])])
        # the library's resolve question: the later fact replaces the fact, the other one doesn't
        examples.append([RESOLVE_PROMPT.format(held=r["fact"], fact=r["later"]), "yes"])
        examples.append([RESOLVE_PROMPT.format(held=r["fact"], fact=r["other"]), "no"])
    rng.shuffle(examples)
    OUT.mkdir(parents=True, exist_ok=True)
    cut = max(1, len(examples) // 10)
    for name, part in (("valid", examples[:cut]), ("train", examples[cut:])):
        with open(OUT / f"{name}.jsonl", "w") as f:
            for p, a in part:
                f.write(json.dumps({"messages": [{"role": "user", "content": p}, {"role": "assistant", "content": a}]}, ensure_ascii=False) + "\n")
    out = {"facts": len(rows), "examples": len(examples), "train": len(examples) - cut, "valid": cut}
    print(out, flush=True)
    return out
