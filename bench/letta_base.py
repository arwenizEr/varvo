"""Letta baseline on LoCoMo retrieval: archival memory, the store Letta's agents search.

Each turn is inserted as one archival passage (tagged with its turn id), and each question is
searched with Letta's own archival search (`agents.passages.search`, the function behind the
agent's `archival_memory_search` tool), top 10. Scored as Varvo's are: the share of evidence turns
found. Embeddings are bge-small-en-v1.5 (Varvo's default), served to Letta by a small
OpenAI-compatible endpoint on this machine; no language model is called (archival search needs
none), and Letta's own agent loop, which decides when to search, is not measured.

Needs Docker (colima) running the self-hosted server, the last release that ships it:
    docker run -d --name letta -p 8283:8283 --add-host=host.docker.internal:host-gateway letta/letta:0.16.8
and its own environment (bench/data/venvs/letta: letta-client==1.12.1 fastapi uvicorn fastembed):
    bench/data/venvs/letta/bin/python bench/letta_base.py [conversations=all]
Writes bench/results/letta_base_<date>.json.
"""
import datetime
import json
import pathlib
import platform
import socket
import subprocess
import sys
import threading
import time

import numpy as np

BENCH = pathlib.Path(__file__).resolve().parent
EMBED = "BAAI/bge-small-en-v1.5"
LETTA = "http://127.0.0.1:8283"


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def embedding_server(port):
    """POST /v1/embeddings, as OpenAI's: what Letta calls to embed passages and queries."""
    import uvicorn
    from fastapi import FastAPI
    from fastembed import TextEmbedding
    model = TextEmbedding(model_name=EMBED, cache_dir=str(pathlib.Path.home() / ".cache/varvo/fastembed"))  # where varvo-mcp keeps it
    app = FastAPI()

    @app.post("/v1/embeddings")
    def embeddings(body: dict):
        texts = body["input"] if isinstance(body["input"], list) else [body["input"]]
        vecs = [v.tolist() for v in model.passage_embed(texts)]
        return {"object": "list", "model": EMBED, "data": [{"object": "embedding", "index": i, "embedding": v} for i, v in enumerate(vecs)],
                "usage": {"prompt_tokens": 0, "total_tokens": 0}}

    # the container reaches this machine through host.docker.internal, so it listens beyond localhost
    threading.Thread(target=uvicorn.run, args=(app,), kwargs={"host": "0.0.0.0", "port": port, "log_level": "warning"}, daemon=True).start()
    for _ in range(600):
        try:
            socket.create_connection(("127.0.0.1", port), timeout=0.5).close()
            return
        except OSError:
            time.sleep(0.5)


def conversations():
    for n, sample in enumerate(json.loads((BENCH / "data" / "locomo10.json").read_text())):
        conv = sample["conversation"]
        turns = [t for k, v in conv.items() if k.startswith("session_") and isinstance(v, list) for t in v]
        known = {t["dia_id"] for t in turns}
        qas = [(qa["question"], ev) for qa in sample["qa"] if qa.get("category") != 5
               for ev in [{e.strip() for x in qa.get("evidence", []) for e in x.split(";")} & known] if ev]
        yield n, [(t["dia_id"], f"{t['speaker']}: {t['text']}") for t in turns], qas


def main():
    from letta_client import Letta
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    port = free_port()
    embedding_server(port)
    client = Letta(base_url=LETTA)
    embedding_config = {"embedding_endpoint_type": "openai", "embedding_endpoint": f"http://host.docker.internal:{port}/v1",
                        "embedding_model": EMBED, "embedding_dim": 384, "embedding_chunk_size": 8000}
    # an agent needs a model config; archival insert and search never call it
    llm_config = {"model": "unused", "model_endpoint_type": "openai", "model_endpoint": f"http://host.docker.internal:{port}/v1", "context_window": 8192}
    scores, t_insert = [], 0.0
    for n, turns, qas in conversations():
        if n >= limit:
            break
        agent = client.agents.create(name=f"locomo{n}-{int(time.time())}", embedding_config=embedding_config, llm_config=llm_config, include_base_tools=False)
        t = time.monotonic()
        for dia, text in turns:
            client.agents.passages.create(agent.id, text=text, tags=[dia])
        t_insert += time.monotonic() - t
        for q, ev in qas:
            res = client.agents.passages.search(agent.id, query=q, top_k=10)
            got = {tag for r in res.results for tag in (r.tags or [])}
            scores.append(len(got & ev) / len(ev))
        client.agents.delete(agent.id)
        print(f"conversation {n}: {len(turns)} turns, {len(qas)} questions, running mean {np.mean(scores):.4f}", flush=True)
    out = {"machine": {"chip": platform.processor() or platform.machine(), "macos": platform.mac_ver()[0]}, "date": datetime.date.today().isoformat(),
           "letta": "letta/letta:0.16.8 (self-hosted server), letta-client 1.12.1", "embeddings": EMBED, "questions": len(scores),
           "metric": "share of evidence turns in the top 10, LoCoMo categories 1-4", "insert_seconds": round(t_insert),
           "results": {"Letta archival search": round(float(np.mean(scores)), 4)}}
    print(json.dumps(out["results"]), flush=True)
    path = BENCH / "results" / f"letta_base_{out['date']}.json"
    path.write_text(json.dumps(out, indent=1))
    print("wrote", path)


if __name__ == "__main__":
    main()
