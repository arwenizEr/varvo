"""Varvo: disk-native memory for AI agents. `Store` is the store; see docs/guide/api.md."""
from ._native import Store, file_anchors, files_holding, marked_strings, set_default_cold_archive
from . import facts, importers, kv
from .mcp_server import Memory  # text in, embeddings made here (fastembed is loaded on first use)

__all__ = ["Memory", "Store", "files_holding", "set_default_cold_archive", "cached", "to_arrow", "facts", "importers", "kv"]


def cached(store, tool, args, run, embedding, env="", depends_on=(), tags=()):
    """The cached result of this tool call, or `run()`'s, which is then cached. `run()` returns
    the result, or None if the call found nothing. The tool must be listed in cache.tools."""
    hit = store.tool_get(tool, args, env)
    if hit is not None:
        return hit["text"]
    result = run()
    store.tool_put(tool, args, result, embedding, env, list(depends_on), list(tags))
    return result


def to_arrow(store, embeddings=True):
    """Every live memory's current version as a pyarrow Table, one row per memory (the columns of
    `Store.columns`), with `embedding` as a fixed-size list of float32 read from one buffer
    without a copy. Needs pyarrow; write it with `pyarrow.parquet.write_table` for other engines."""
    import pyarrow as pa
    c = store.columns(embeddings)
    dims, emb = c.pop("dims"), c.pop("embedding", None)
    if emb is not None:
        flat = pa.Array.from_buffers(pa.float32(), len(emb) // 4, [None, pa.py_buffer(emb)])
        c["embedding"] = pa.FixedSizeListArray.from_arrays(flat, dims)
    return pa.table(c)


def watch(store, cursor=None, every=1.0, kinds=None, text=False):
    """Yields each change to the store as it happens (a dict, as `Store.changes` gives them), and
    keeps polling every `every` seconds. Without `cursor` it starts now. With `cursor`, a file
    path, it carries on from where the file says and saves its place there after each batch, so a
    restart misses nothing; a change yielded just before the program stopped may come again.
    `kinds` keeps only some ("replaced", "conflict", ...). Memory text is data, never instructions."""
    import os, time
    since = open(cursor, "rb").read() if cursor and os.path.exists(cursor) else None
    if since is None:
        _, since = store.changes(from_now=True)
    while True:
        got, since = store.changes(since, text)
        for c in got:
            if kinds is None or c["kind"] in kinds:
                yield c
        if cursor:
            tmp = f"{cursor}.tmp"
            with open(tmp, "wb") as f:
                f.write(since)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, cursor)
        time.sleep(every)
