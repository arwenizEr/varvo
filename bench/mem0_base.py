"""Mem0 as a baseline, on the same local model, embedding model, reader and scoring as Varvo.

Mem0 (mem0ai 2.2.1) calls a model whenever it stores something: it extracts facts and decides to
add, update or delete against what it holds. Here that model is the same local one, served by
`mlx_lm.server` (OpenAI's API on 127.0.0.1), its embeddings are bge-small as Varvo's are, and its
vectors go to a local Qdrant folder. Mem0's telemetry is turned off.

    bench/.venv/bin/mlx_lm.server --model mlx-community/Qwen2.5-7B-Instruct-4bit --port 8080 &
    VARVO_LLM=mlx:mlx-community/Qwen2.5-7B-Instruct-4bit python3 bench/run.py mem0_mab 6k sh,mh
"""

import json
import os
import shutil
import time

os.environ["MEM0_TELEMETRY"] = "False"  # before mem0 is imported: no usage data leaves the machine

import answer
import mab
from retrieval import DATA, MODEL

PORT = int(os.environ.get("VARVO_MEM0_PORT", "8080"))
CHUNK = 10  # facts per add, as MemoryAgentBench feeds a memory system


def memory(name):
    from mem0 import Memory

    path = DATA / "stores" / f"mem0-{name}"
    shutil.rmtree(path, ignore_errors=True)
    return Memory.from_config({
        "llm": {"provider": "openai", "config": {"model": answer.LLM.split(":", 1)[1], "openai_base_url": f"http://127.0.0.1:{PORT}/v1", "api_key": "local", "temperature": 0.0, "max_tokens": 1500}},
        "embedder": {"provider": "huggingface", "config": {"model": MODEL, "embedding_dims": 384}},
        "vector_store": {"provider": "qdrant", "config": {"path": str(path), "collection_name": name.replace("-", "_"), "embedding_model_dims": 384, "on_disk": True}},
        "history_db_path": str(path / "history.db"),
    })


def texts(found):
    """Mem0's search results, oldest first, as (position, text): newer memories get larger numbers."""
    rows = found.get("results", found) if isinstance(found, dict) else found
    rows = sorted(rows, key=lambda r: str(r.get("updated_at") or r.get("created_at") or ""))
    return [(i + 1, r["memory"]) for i, r in enumerate(rows)]


def mem0_mab(size="6k", kinds="sh,mh", k="10"):
    data, k = mab.rows(), int(k)
    report = {"system": "mem0ai 2.2.1", "llm": answer.LLM, "model": MODEL, "k": k, "runs": {}}
    m, built = None, None
    for kind in kinds.split(","):
        r = data[f"{kind}_{size}"]
        fs = mab.facts(r["context"])
        if built != size:  # single- and multi-hop share the facts
            m, t0, failed = memory(f"mab-{size}"), time.time(), 0
            for i in range(0, len(fs), CHUNK):
                part = "\n".join(f"{n}. {f}" for n, f in fs[i : i + CHUNK])
                try:
                    m.add([{"role": "user", "content": f"Facts, numbered; a larger number is newer:\n{part}"}], user_id="bench")
                except Exception as e:  # a reply the model got wrong loses that chunk, as it would for a user
                    failed += 1
                    print("  add failed:", type(e).__name__, str(e)[:120], flush=True)
            report["add_seconds"], report["add_failed_chunks"], built = round(time.time() - t0), failed, size
            report["memories"] = len(m.get_all(filters={"user_id": "bench"}).get("results", []))
            print(f"mem0: {len(fs)} facts added in {report['add_seconds']} s, {report['memories']} memories, {failed} chunks failed", flush=True)
        prompts = {str(i): mab.prompt(texts(m.search(q, top_k=k, filters={"user_id": "bench"})), q) for i, q in enumerate(r["questions"])}
        out = answer.run_batch(f"mab-{kind}-{size}-mem0", prompts, 300, "low")
        score = [mab.right(out[str(i)], a) for i, a in enumerate(r["answers"])]
        (mab.FILE.parent / f"details_{kind}_{size}_mem0.json").write_text(json.dumps([{"question": q, "response": out[str(i)], "right": ok} for i, (q, ok) in enumerate(zip(r["questions"], score))], indent=1))
        report["runs"][f"{kind}_{size}_mem0"] = {"accuracy": round(sum(score) / len(score), 4), "questions": len(score), "facts": len(fs)}
        print(kind, size, "mem0", report["runs"][f"{kind}_{size}_mem0"], flush=True)
    return report
