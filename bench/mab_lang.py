"""MemoryAgentBench's facts that change (mab.py) in other languages: the facts, questions and accepted
answers translated by the local reader model, then keyed, walked and answered exactly as mab.py does,
with a multilingual embedding for every language, English too, so the languages differ only in their
text. An answer counts in English or as translated. VARVO_TRANSLATE_LLM picks another model to
translate (the reader by default).

    VARVO_LLM=mlx:mlx-community/Qwen2.5-7B-Instruct-4bit VARVO_KEY_LLM=mlx:mlx-community/Qwen3.5-9B-4bit \
        python3 bench/run.py mab_lang 6k en,tr,zh rag,varvo_key,varvo_key_qlib
"""
import os

import numpy as np

import answer
import mab

ML = "intfloat/multilingual-e5-small"
LANGS = {"tr": "Turkish", "zh": "Simplified Chinese"}
TRANSLATE = (
    "Translate this text into {lang}. Keep the names of people, works and organisations as written. "
    "Write only the translation.\nText: {text}"
)
TRANSLATE_LLM = os.environ.get("VARVO_TRANSLATE_LLM")  # the reader model when unset
_model = None


def embed(texts, prefix=""):
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer

        _model = SentenceTransformer(ML, device="mps")
    # e5 marks what is searched for and what is searched
    return _model.encode([(prefix or "passage: ") + t for t in texts], batch_size=256, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False).astype(np.float32)


def translate(text, lang):
    reply = answer.ask(TRANSLATE.format(lang=LANGS[lang], text=text), 200, TRANSLATE_LLM)[0].strip()
    return (reply.splitlines() or [text])[0].strip() or text


def rows(size, lang):
    out = {}
    for kind in ("sh", "mh"):
        r = mab.rows()[f"{kind}_{size}"]
        if lang == "en":
            out[f"{kind}_{size}-{lang}"] = {"context": r["context"], "questions": list(r["questions"]), "answers": [list(a) for a in r["answers"]]}
            continue
        context = "\n".join(f"{n}. {translate(f, lang)}" for n, f in mab.facts(r["context"]))
        out[f"{kind}_{size}-{lang}"] = {
            "context": context,
            "questions": [translate(q, lang) for q in r["questions"]],
            "answers": [list(a) + [translate(x, lang) for x in a] for a in r["answers"]],
        }
    return out


def mab_lang(size="6k", langs="en,tr,zh", systems="rag,varvo_key,varvo_key_qlib"):
    data = {}
    for lang in langs.split(","):  # every translation first, by the reader model: one model loaded at a time
        data.update(rows(size, lang))
    mab.rows, mab.embed, mab.QUERY_PREFIX, mab.MODEL = (lambda: data), embed, "query: ", ML
    report = {"model": ML, "llm": answer.LLM, "key_llm": mab.KEY_LLM, "runs": {}}
    for lang in langs.split(","):
        report["runs"].update(mab.mab(f"{size}-{lang}", "sh,mh", systems)["runs"])
    return report


def key_agreement(size="6k", lang="zh"):
    """Why keys merge fewer conflicts in another language: the pairs of facts whose first English
    keys (KEY_PROMPT, VARVO_KEY_LLM) are equal, and the keys the same model writes for their
    translations, before any resolution: equal, differing only in the property, or in the subject;
    a differing subject the other fact's text doesn't hold, and of those, one in Latin letters and
    the other in Chinese characters. Translations and keys come from the model cache."""
    import collections
    import re

    from varvo.facts import KEY_PROMPT, key_from_reply

    keys = {}
    for code in ("en", lang):
        fs = mab.facts(rows(size, code)[f"sh_{size}-{code}"]["context"])
        keys[code] = {n: (f, key_from_reply(answer.ask(KEY_PROMPT.format(fact=f), 64, mab.KEY_LLM)[0])) for n, f in fs}
    groups = collections.defaultdict(list)
    for n, (_, k) in keys["en"].items():
        if k:
            groups[k.lower()].append(n)
    latin, han = re.compile("[a-z]"), re.compile("[一-鿿]")
    out = collections.Counter()
    for g in groups.values():
        for a, b in zip(sorted(g), sorted(g)[1:]):
            (ta, ka), (tb, kb) = keys[lang][a], keys[lang][b]
            out["pairs"] += 1
            if not ka or not kb:
                out["unkeyed"] += 1
                continue
            (sa, pa), (sb, pb) = ([x.strip().lower() for x in k.split("|", 1)] for k in (ka, kb))
            if (sa, pa) == (sb, pb):
                out["same_key"] += 1
            elif sa == sb:
                out["property_differs"] += 1
            else:
                out["subject_differs"] += 1
                if sa not in tb.lower() or sb not in ta.lower():
                    out["subject_not_in_other_text"] += 1
                    out["latin_against_chinese"] += any(latin.search(x) and not han.search(x) for x in (sa, sb)) and any(han.search(x) for x in (sa, sb))
    return dict(out)
