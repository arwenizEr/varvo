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
