"""Varvo as a LlamaIndex vector store (docs/guide/frameworks.md).

Each node is a Varvo memory. Its node id and its source document's id are kept as entities on it,
so nodes can be found, replaced and deleted by those ids; the node itself (metadata, relations)
is kept in the memory's provenance, as LlamaIndex's own node dict.
"""
from __future__ import annotations

import json
import os
from typing import Any, List, Optional, Sequence

import varvo
from llama_index.core.bridge.pydantic import PrivateAttr
from llama_index.core.schema import BaseNode, MetadataMode
from llama_index.core.vector_stores.types import BasePydanticVectorStore, FilterCondition, FilterOperator, MetadataFilters, VectorStoreQuery, VectorStoreQueryResult
from llama_index.core.vector_stores.utils import metadata_dict_to_node, node_to_metadata_dict

__all__ = ["VarvoVectorStore"]

SOURCES = ["user", "agent", "tool", "web", "derived", "system"]


def _node_term(node_id: str) -> str:
    return "li:" + node_id.encode().hex()


def _doc_term(doc_id: str) -> str:
    return "lidoc:" + doc_id.encode().hex()


def _keeps(node: BaseNode, filters: Optional[MetadataFilters]) -> bool:
    """Exact-match metadata filters; other operators are refused rather than ignored."""
    if filters is None or not filters.filters:
        return True
    results = []
    for f in filters.filters:
        if isinstance(f, MetadataFilters):
            results.append(_keeps(node, f))
            continue
        if f.operator not in (FilterOperator.EQ, FilterOperator.NE):
            raise NotImplementedError(f"Varvo's LlamaIndex store filters with == and != only, not {f.operator.value}")
        same = node.metadata.get(f.key) == f.value
        results.append(same if f.operator == FilterOperator.EQ else not same)
    if filters.condition == FilterCondition.OR:
        return any(results)
    if filters.condition == FilterCondition.NOT:
        return not any(results)
    return all(results)


class VarvoVectorStore(BasePydanticVectorStore):
    """A LlamaIndex vector store over a Varvo store.

    `VarvoVectorStore.open(path, dims)` opens the store at `path` (made if missing for embeddings of
    `dims` numbers), as its owner or as a guest. Pass `passphrase=` or `key=` for an encrypted store,
    and `trust=` and `source=` for what the nodes are (by default 2 and "agent").
    """

    stores_text: bool = True
    trust: int = 2
    source: str = "agent"
    _store: Any = PrivateAttr()

    def __init__(self, store: "varvo.Store", **kwargs: Any):
        super().__init__(**kwargs)
        self._store = store

    @classmethod
    def open(cls, path: str, dims: int, *, model_id: str = "llama-index", passphrase: Optional[str] = None, key: Optional[bytes] = None, **kwargs: Any) -> "VarvoVectorStore":
        secret = {k: v for k, v in (("passphrase", passphrase), ("key", key)) if v is not None}
        if os.path.exists(os.path.join(path, "MANIFEST")):
            store = varvo.Store.join(path, **secret)
        else:
            store = varvo.Store.create(path, model_id, dims, **secret)
        return cls(store, **kwargs)

    @property
    def client(self) -> Any:
        return self._store

    def close(self) -> None:
        self._store.close()

    def _varvo_ids(self, term: str) -> List[str]:
        return self._store.with_entity(term)

    def add(self, nodes: Sequence[BaseNode], **kwargs: Any) -> List[str]:
        if len({n.node_id for n in nodes}) < len(nodes):
            raise ValueError("a node id appears twice in one call")
        old = {n.node_id: self._varvo_ids(_node_term(n.node_id)) for n in nodes}
        for node_id, varvo_ids in old.items():  # checked before anything is written
            for v in varvo_ids:
                m = self._store.get(v)
                if m is not None and m["trust"] > self.trust:
                    raise ValueError(f"Trust: node {node_id!r} is kept at trust {m['trust']}; this store writes at {self.trust}, so it may not replace it")
        for node in nodes:
            embedding = node.get_embedding()  # LlamaIndex embeds nodes before it adds them
            terms = [_node_term(node.node_id)] + ([_doc_term(node.ref_doc_id)] if node.ref_doc_id else [])
            provenance = json.dumps({"origin": "llama-index", "node": node_to_metadata_dict(node, remove_text=True, flat_metadata=False)})
            self._store.write(node.get_content(metadata_mode=MetadataMode.NONE), embedding, trust=self.trust, source_kind=SOURCES.index(self.source), provenance=provenance, entities=terms)
        self._store.flush()
        for varvo_ids in old.values():  # the same node again replaces it, once the new one is written
            for v in varvo_ids:
                self._store.delete(v)
        return [n.node_id for n in nodes]

    @staticmethod
    def _node(text: str, provenance: Optional[str]) -> BaseNode:
        node = metadata_dict_to_node(json.loads(provenance or "{}")["node"], text=text)
        return node

    def delete(self, ref_doc_id: str, **delete_kwargs: Any) -> None:
        for varvo_id in self._varvo_ids(_doc_term(ref_doc_id)):
            self._store.delete(varvo_id)

    def get_nodes(self, node_ids: Optional[List[str]] = None, filters: Optional[MetadataFilters] = None) -> List[BaseNode]:
        if node_ids is None:
            raise NotImplementedError("Varvo's LlamaIndex store gets nodes by id")
        out = []
        for node_id in node_ids:
            for varvo_id in self._varvo_ids(_node_term(node_id)):
                m = self._store.get(varvo_id)
                if m is not None:
                    node = self._node(m["text"], m["provenance"])
                    if _keeps(node, filters):
                        out.append(node)
        return out

    def delete_nodes(self, node_ids: Optional[List[str]] = None, filters: Optional[MetadataFilters] = None, **delete_kwargs: Any) -> None:
        for node in self.get_nodes(node_ids, filters):
            for varvo_id in self._varvo_ids(_node_term(node.node_id)):
                self._store.delete(varvo_id)

    def query(self, query: VectorStoreQuery, **kwargs: Any) -> VectorStoreQueryResult:
        k = query.similarity_top_k
        narrowed = bool(query.filters and query.filters.filters) or query.doc_ids or query.node_ids
        # filters are applied to a wider set of candidates, so k can still be met
        if not query.query_embedding:
            raise ValueError("Varvo's LlamaIndex store needs the query's embedding (query_embedding); the query string only adds exact words")
        hits = self._store.search(query.query_str or "", query.query_embedding or [], k=k * 8 if narrowed else k, meaning_weight=None if query.query_str else 1.0)
        nodes, scores, ids = [], [], []
        for h in hits:
            node = self._node(h["text"], h["provenance"])
            if query.node_ids and node.node_id not in query.node_ids:
                continue
            if query.doc_ids and node.ref_doc_id not in query.doc_ids:
                continue
            if not _keeps(node, query.filters):
                continue
            nodes.append(node)
            scores.append(h["similarity"])  # cosine, so similarity cutoffs work
            ids.append(node.node_id)
            if len(nodes) == k:
                break
        return VectorStoreQueryResult(nodes=nodes, similarities=scores, ids=ids)
