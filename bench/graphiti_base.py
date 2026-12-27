"""Zep baseline on LoCoMo retrieval: Graphiti, Zep's open-source graph engine, on a free local model.

Each turn of a conversation is one episode (named by its turn id, at its session's time), added
in order as Graphiti expects; then each question is searched and the turns behind its top 10 are
scored as Varvo's are: the share of evidence turns found.
- "edges": Graphiti's default search (facts, hybrid BM25 + vector, RRF); a fact's turns are the
  episodes it was extracted from, counted for the facts in its top 10.
- "episodes": the top 10 episodes themselves.
The model is a local one (llama.cpp's llama-server, OpenAI-compatible, the JSON schema enforced
while decoding), not the GPT-4-class model Graphiti is built for, so this is a lower bound for it.
Embeddings are bge-small-en-v1.5, as Varvo's default; telemetry is off; the graph is FalkorDB Lite
(embedded). Varvo runs on exactly the same turns and questions.

    bench/data/venvs/graphiti/bin/python bench/graphiti_base.py [conversation=0] [turns=all]

Needs its own environment (graphiti-core[falkordblite,sentence-transformers]==1.0.1); the model server is llama.cpp (`brew install llama.cpp`),
see bench/README.md. Writes bench/results/graphiti_base_<date>_c<n>....json.

A whole conversation takes a day or more on a laptop, so a run can stop and go on: `touch
bench/data/STOP` (or under 4 GB free disk) ends it after the current turn and scores the turns
stored so far; the same command later goes on from there (the graph and the list of stored turns
are in bench/data/graphiti/; delete that folder to start again).
"""
import os

os.environ["GRAPHITI_TELEMETRY_ENABLED"] = "false"  # nothing leaves the machine

import asyncio  # noqa: E402
import datetime  # noqa: E402
import json  # noqa: E402
import pathlib  # noqa: E402
import platform  # noqa: E402
import shutil  # noqa: E402
import socket  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

from graphiti_core import Graphiti  # noqa: E402
from graphiti_core.cross_encoder.client import CrossEncoderClient  # noqa: E402
from graphiti_core.driver.falkordb_driver import FalkorDriver  # noqa: E402
from graphiti_core.embedder.client import EmbedderClient  # noqa: E402
from graphiti_core.llm_client import LLMRuntime, LLMTransport  # noqa: E402
from graphiti_core.llm_client.config import LLMConfig  # noqa: E402
from graphiti_core.llm_client.openai_generic_client import OpenAIGenericClient  # noqa: E402
from graphiti_core.search.search_config import SearchScope  # noqa: E402
from redislite.async_falkordb_client import AsyncFalkorDB  # noqa: E402

BENCH = pathlib.Path(__file__).resolve().parent
# llama.cpp enforces the JSON schema while decoding: with the schema only in the prompt (mlx_lm.server),
# Qwen2.5-7B lost 8 of 30 turns to malformed replies and Qwen3.5-9B 26 of 30
LLM = os.environ.get("GRAPHITI_LLM", "bartowski/Qwen2.5-7B-Instruct-GGUF:Q4_K_M")
EMBED = "BAAI/bge-small-en-v1.5"
MIN_FREE = 4 << 30  # bytes free on disk below which no more turns are stored


class Embedder(EmbedderClient):
    def __init__(self):
        from sentence_transformers import SentenceTransformer
        self.m = SentenceTransformer(EMBED, device="cpu")

    def _enc(self, texts):
        return self.m.encode(texts, normalize_embeddings=True).tolist()

    async def create(self, input_data):
        return self._enc([input_data if isinstance(input_data, str) else str(input_data)])[0]

    async def create_batch(self, input_data_list):
        return self._enc(input_data_list)


class NoRerank(CrossEncoderClient):
    """Search uses RRF; this only keeps Graphiti from building its OpenAI reranker."""

    async def rank(self, query, passages):
        raise RuntimeError("no cross-encoder in this baseline")


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def when(s):
    return datetime.datetime.strptime(s.strip(), "%I:%M %p on %d %B, %Y").replace(tzinfo=datetime.timezone.utc)


def conversation(n, limit):
    sample = json.loads((BENCH / "data" / "locomo10.json").read_text())[n]
    conv = sample["conversation"]
    turns = []
    for k in sorted((k for k in conv if k.startswith("session_") and isinstance(conv[k], list)), key=lambda k: int(k.split("_")[1])):
        at = when(conv[f"{k}_date_time"])
        turns += [(t["dia_id"], f"{t['speaker']}: {t['text']}", at) for t in conv[k]]
    turns = turns[:limit] if limit else turns
    known = {d for d, _, _ in turns}
    qas = [(qa["question"], ev) for qa in sample["qa"] if qa.get("category") != 5
           for ev in [{e.strip() for x in qa.get("evidence", []) for e in x.split(";")}] if ev and ev <= known]
    return turns, qas


def varvo_scores(turns, qas):
    """Varvo on the same turns, in the bench environment (its own process: no mixing of packages)."""
    code = f"""
import json, sys, tempfile
sys.path.insert(0, {str(BENCH)!r})
import numpy as np, varvo
from fastembed import TextEmbedding
from varvo.mcp_server import model_cache
m = TextEmbedding(model_name={EMBED!r}, cache_dir=model_cache())
turns, qas = json.load(sys.stdin)
E = np.array(list(m.passage_embed([t for _, t in turns])), dtype=np.float32)
Q = np.array(list(m.query_embed([q for q, _ in qas])), dtype=np.float32)
s = varvo.Store.create(tempfile.mkdtemp() + "/s", {EMBED!r}, E.shape[1], strength_weight=0.0)
dia = dict(zip(s.write_many([t for _, t in turns], E.tolist()), [d for d, _ in turns]))
s.sleep()
print(json.dumps([len({{dia[h[0]] for h in s.recall(q, Q[i].tolist(), k=10)}} & set(ev)) / len(ev) for i, (q, ev) in enumerate(qas)]))
"""
    out = subprocess.run([str(BENCH / ".venv" / "bin" / "python"), "-c", code], input=json.dumps([[[d, t] for d, t, _ in turns], [[q, sorted(ev)] for q, ev in qas]]),
                         capture_output=True, text=True, env={**os.environ, "HF_HUB_OFFLINE": "1"}, check=True)
    return json.loads(out.stdout.strip().splitlines()[-1])


async def graphiti_scores(turns, qas, port, log, state):
    # the graph and the turns already stored live in `state`, so a run stopped (bench/data/STOP,
    # low disk) scores what it has and the next run of the same arguments goes on from there
    state.mkdir(parents=True, exist_ok=True)
    done_file = state / "done.json"
    done = json.loads(done_file.read_text()) if done_file.exists() else {"stored": {}, "failed": [], "seconds": 0.0}
    db = AsyncFalkorDB(str(state / "graph.db"))
    driver = FalkorDriver(falkor_db=db, database="locomo")
    llm = OpenAIGenericClient(LLMConfig(api_key="local", model=LLM, small_model=LLM, base_url=f"http://127.0.0.1:{port}/v1", max_tokens=2048))  # json_schema: enforced
    runtime = LLMRuntime(model=LLMTransport(llm, models=[LLM]).model(LLM))
    g = Graphiti(graph_driver=driver, llm_runtime=runtime, embedder=Embedder(), cross_encoder=NoRerank())
    await g.build_indices_and_constraints()
    t0, before = time.monotonic(), done["seconds"]
    for i, (dia, text, at) in enumerate(turns):
        if dia in done["stored"] or dia in done["failed"]:
            continue
        # a long run on a busy Mac swaps, and swap takes the disk: stop storing before it is full
        if shutil.disk_usage("/").free < MIN_FREE or (BENCH / "data" / "STOP").exists():
            log(f"stopped after {i} turns: STOP file or under {MIN_FREE >> 30} GB free on disk")
            break
        try:
            r = await g.add_episode(name=dia, episode_body=text, source_description="conversation turn", reference_time=at, group_id="locomo")
            done["stored"][dia] = r.episode.uuid
        except Exception as e:  # a reply the local model got wrong: that turn is lost to Graphiti, and counted
            done["failed"].append(dia)
            log(f"turn {dia} failed: {type(e).__name__}: {str(e)[:160]}")
        await db.connection.execute_command("SAVE")  # the graph on disk matches done.json after every turn
        done["seconds"] = before + time.monotonic() - t0
        tmp = done_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(done))
        tmp.replace(done_file)
        if i % 10 == 9:
            log(f"{i + 1}/{len(turns)} turns, {done['seconds']:.0f} s, {len(done['failed'])} failed")
    names = {u: d for d, u in done["stored"].items()}
    failed, ingest_s = len(done["failed"]), done["seconds"]
    stored = set(done["stored"]) | set(done["failed"])
    turns[:] = [t for t in turns if t[0] in stored]
    qas[:] = [(q, ev) for q, ev in qas if ev <= stored]  # only questions whose evidence was stored
    edges, episodes = [], []
    for q, ev in qas:
        r = await g.search(q, group_ids=["locomo"], scope=SearchScope.edges, limit=10)
        got = {names.get(u) for e in r.edges for u in (e.episodes or [])}
        edges.append(len(got & ev) / len(ev))
        r = await g.search(q, group_ids=["locomo"], scope=SearchScope.episodes, limit=10)
        got = {names.get(e.uuid) for e in r.episodes}
        episodes.append(len(got & ev) / len(ev))
    await g.close()
    return edges, episodes, failed, ingest_s


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    limit = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    turns, qas = conversation(n, limit)
    print(f"conversation {n}: {len(turns)} turns, {len(qas)} questions", flush=True)
    port = free_port()
    srv = subprocess.Popen(["llama-server", "-hf", LLM, "--port", str(port), "-c", "16384", "--jinja",
                            # its prompt cache in RAM grows to 8 GB by default and pushed a long run into swap
                            "--cache-ram", "0"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        import urllib.request
        for _ in range(7200):  # the first run downloads the model; ready once /health answers 200
            try:
                if urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1).status == 200:
                    break
            except OSError:
                pass
            time.sleep(0.5)
        edges, episodes, failed, ingest_s = asyncio.run(graphiti_scores(turns, qas, port, lambda m: print(m, flush=True),
                                                                       BENCH / "data" / "graphiti" / f"c{n}{'_t' + str(limit) if limit else ''}"))
    finally:
        srv.terminate()
        srv.wait()
    if not qas:
        print(f"{len(turns)} turns stored, no question covered yet: nothing to score", flush=True)
        return
    varvo = varvo_scores(turns, qas)
    mean = lambda v: round(sum(v) / len(v), 4)
    out = {"machine": {"chip": platform.processor() or platform.machine(), "macos": platform.mac_ver()[0]}, "date": datetime.date.today().isoformat(),
           "graphiti": "graphiti-core 1.0.1, FalkorDB Lite", "llm": LLM + " (local, llama-server, schema enforced)", "embeddings": EMBED,
           "conversation": n, "turns_stored": len(turns), "questions": len(qas), "turns_failed": failed, "ingest_seconds": round(ingest_s),
           "metric": "share of evidence turns among the turns behind the top 10, LoCoMo categories 1-4",
           "results": {"Graphiti, facts (default search)": mean(edges), "Graphiti, episodes": mean(episodes), "Varvo (default)": mean(varvo)}}
    print(json.dumps(out["results"]), flush=True)
    path = BENCH / "results" / f"graphiti_base_{out['date']}_c{n}{'_t' + str(limit) if limit else ''}_{LLM.split('/')[-1].replace(':', '-')}.json"
    path.write_text(json.dumps(out, indent=1))
    print("wrote", path)


if __name__ == "__main__":
    main()
