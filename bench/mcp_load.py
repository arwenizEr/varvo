"""Load test of varvo-mcp over HTTP: N concurrent MCP clients, each looping over recall (80%) and
remember (20%) for a fixed time, at several concurrency levels. Reports per-tool latency
percentiles, throughput and errors, and the server's own recall histogram from /metrics.

    HF_HUB_OFFLINE=1 bench/.venv/bin/python bench/mcp_load.py [--memories 2000] [--seconds 20] [--levels 1,4,16,32]

The server runs as its own process (`varvo-mcp --http`), as in production; the clients share this
one. Writes bench/results/mcp_load_<date>.json.
"""
import argparse
import asyncio
import datetime
import json
import os
import random
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request

from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run import machine  # noqa: E402

TOKEN = "load-test-token-0123456789"
WORDS = "deploy billing invoice server client meeting friday report budget design review release note bug fix user team office paris berlin lisbon porto data model cache disk".split()


def sentence(r: random.Random) -> str:
    return " ".join(r.choice(WORDS) for _ in range(12))


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def pct(xs, p):
    xs = sorted(xs)
    return round(xs[min(len(xs) - 1, int(p * (len(xs) - 1)))] * 1e3, 2) if xs else None


async def worker(url, seed, until, out, errors):
    r = random.Random(seed)
    async with streamablehttp_client(url, headers={"Authorization": f"Bearer {TOKEN}"}) as (rd, wr, _):
        async with ClientSession(rd, wr) as s:
            await s.initialize()
            while time.monotonic() < until:
                tool, args = ("recall", {"query": sentence(r), "k": 5}) if r.random() < 0.8 else ("remember", {"text": sentence(r)})
                t = time.monotonic()
                try:
                    res = await s.call_tool(tool, args)
                    if res.isError:
                        errors.append(f"{tool}: {res.content[0].text[:120]}")
                        continue
                except Exception as e:  # a dropped connection counts as an error, not a crash of the test
                    errors.append(f"{tool}: {type(e).__name__}: {e}")
                    continue
                out.setdefault(tool, []).append(time.monotonic() - t)


async def level(url, n, seconds):
    out, errors = {}, []
    until = time.monotonic() + seconds
    t0 = time.monotonic()
    await asyncio.gather(*(worker(url, 1000 * n + i, until, out, errors) for i in range(n)))
    wall = time.monotonic() - t0
    calls = sum(len(v) for v in out.values())
    return {"clients": n, "seconds": round(wall, 1), "calls": calls, "calls_per_second": round(calls / wall, 1), "errors": len(errors), "error_samples": errors[:3],
            **{tool: {"calls": len(v), "p50_ms": pct(v, 0.5), "p90_ms": pct(v, 0.9), "p99_ms": pct(v, 0.99)} for tool, v in sorted(out.items())}}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--memories", type=int, default=2000)
    p.add_argument("--seconds", type=float, default=20)
    p.add_argument("--levels", default="1,4,16,32")
    a = p.parse_args()
    store = tempfile.mkdtemp() + "/store"
    from varvo.mcp_server import Memory  # loads the embedding model here, once, to fill the store
    r = random.Random(7)
    m = Memory.open(store)
    t = time.monotonic()
    for i in range(a.memories):
        m.remember(f"{sentence(r)} ({i})")
    m.close()
    print(f"filled {a.memories} memories in {time.monotonic() - t:.0f} s", flush=True)
    port = free_port()
    env = {**os.environ, "VARVO_MCP_TOKEN": TOKEN}
    srv = subprocess.Popen([os.path.join(os.path.dirname(sys.executable), "varvo-mcp"), "--store", store, "--http", f"127.0.0.1:{port}"], env=env, stderr=subprocess.DEVNULL)
    try:
        url = f"http://127.0.0.1:{port}/mcp"
        for _ in range(600):  # the server loads its model before it listens
            try:
                socket.create_connection(("127.0.0.1", port), timeout=0.2).close()
                break
            except OSError:
                time.sleep(0.1)
        results = []
        for n in [int(x) for x in a.levels.split(",")]:
            res = asyncio.run(level(url, n, a.seconds))
            print(json.dumps(res), flush=True)
            results.append(res)
        req = urllib.request.Request(f"http://127.0.0.1:{port}/metrics", headers={"Authorization": f"Bearer {TOKEN}"})
        server_side = [l for l in urllib.request.urlopen(req).read().decode().splitlines() if l.startswith(("varvo_recall_seconds", "varvo_memories "))]
    finally:
        srv.terminate()
        srv.wait()
    out = {"machine": machine(), "date": datetime.date.today().isoformat(), "memories": a.memories, "mix": "80% recall k=5, 20% remember", "levels": results, "server_metrics": server_side}
    path = os.path.join(os.path.dirname(__file__), "results", f"mcp_load_{out['date']}.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print("wrote", path)


if __name__ == "__main__":
    main()
