"""Varvo: disk-native memory for AI agents. `Store` is the store; see docs/guide/api.md."""
from ._native import Store, file_anchors, files_holding, marked_strings, set_default_cold_archive
from . import facts, importers, kv
from .mcp_server import Memory  # text in, embeddings made here (fastembed is loaded on first use)

__all__ = ["Memory", "Store", "files_holding", "set_default_cold_archive", "cached", "facts", "importers", "kv"]


def cached(store, tool, args, run, embedding, env="", depends_on=(), tags=()):
    """The cached result of this tool call, or `run()`'s, which is then cached. `run()` returns
    the result, or None if the call found nothing. The tool must be listed in cache.tools."""
    hit = store.tool_get(tool, args, env)
    if hit is not None:
        return hit["text"]
    result = run()
    store.tool_put(tool, args, result, embedding, env, list(depends_on), list(tags))
    return result
