"""Static embedding models (model2vec's potion, a lookup table averaged per text, no network) against
bge-small, the MCP server's default: retrieval on three BEIR sets through Varvo's recall, meaning
alone and fused with keywords, and embedding speed through FastEmbed on the CPU, as varvo-mcp runs.
    python3 bench/run.py static_embed
"""
import time

from domains import dataset, measure

MODELS = ("BAAI/bge-small-en-v1.5", "minishlab/potion-retrieval-32M", "minishlab/potion-multilingual-128M",
          "minishlab/blink-8M", "minishlab/blink-multilingual-64M")


def speed(model, texts):
    """Documents a second, embedding `texts` with FastEmbed on the CPU (after one warm-up batch)."""
    from domains import static_model
    if model.startswith("minishlab/"):
        m = static_model(model)
        run = m.encode if hasattr(m, "encode") else lambda x: list(m.embed(x, batch_size=256))
    else:
        from fastembed import TextEmbedding
        m = TextEmbedding(model)
        run = lambda x: list(m.embed(x, batch_size=256))
    run(texts[:64])
    t = time.perf_counter()
    run(texts)
    docs = len(texts) / (time.perf_counter() - t)
    t = time.perf_counter()
    for q in texts[:200]:
        run([q])
    return {"docs_per_second": round(docs), "one_query_ms": round((time.perf_counter() - t) / 200 * 1e3, 2)}


def static_embed(*names):
    names = names or ("scifact", "nfcorpus", "fiqa")
    texts = [t for _, t in dataset("fiqa")[0][:4096]]
    out = {"speed_fiqa_4096_docs": {m: speed(m, texts) for m in MODELS}}
    print(out, flush=True)
    for n in names:
        for m in MODELS:
            r = measure(n, m)
            out[f"{n} {m}"] = r
            print(n, m, {k: v for k, v in r.items() if "Varvo" in k or "exact" in k}, flush=True)
    return out
