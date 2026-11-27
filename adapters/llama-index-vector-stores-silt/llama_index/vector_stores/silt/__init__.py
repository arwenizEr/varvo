"""Silt as a LlamaIndex vector store (docs/guide/frameworks.md).

Each node is a Silt memory. Its node id and its source document's id are kept as entities on it,
so nodes can be found, replaced and deleted by those ids; the node itself (metadata, relations)
is kept in the memory's provenance, as LlamaIndex's own node dict.
"""
from __future__ import annotations

import json
import os
from typing import Any, List, Optional, Sequence

import silt_memory
from llama_index.core.bridge.pydantic import PrivateAttr
from llama_index.core.schema import BaseNode, MetadataMode
from llama_index.core.vector_stores.types import BasePydanticVectorStore, FilterCondition, FilterOperator, MetadataFilters, VectorStoreQuery, VectorStoreQueryResult
from llama_index.core.vector_stores.utils import metadata_dict_to_node, node_to_metadata_dict

__all__ = ["SiltVectorStore"]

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
            raise NotImplementedError(f"Silt's LlamaIndex store filters with == and != only, not {f.operator.value}")
        same = node.metadata.get(f.key) == f.value
        results.append(same if f.operator == FilterOperator.EQ else not same)
    if filters.condition == FilterCondition.OR:
        return any(results)
    if filters.condition == FilterCondition.NOT:
        return not any(results)
    return all(results)


class SiltVectorStore(BasePydanticVectorStore):
    """A LlamaIndex vector store over a Silt store.

    `SiltVectorStore.open(path, dims)` opens the store at `path` (made if missing for embeddings of
    `dims` numbers), as its owner or as a guest. Pass `passphrase=` or `key=` for an encrypted store,
    and `trust=` and `source=` for what the nodes are (by default 2 and "agent").
    """

    stores_text: bool = True
    trust: int = 2
    source: str = "agent"
    _store: Any = PrivateAttr()

    def __init__(self, store: "silt_memory.Store", **kwargs: Any):
        super().__init__(**kwargs)
        self._store = store

    @classmethod
    def open(cls, path: str, dims: int, *, model_id: str = "llama-index", passphrase: Optional[str] = None, key: Optional[bytes] = None, **kwargs: Any) -> "SiltVectorStore":
        secret = {k: v for k, v in (("passphrase", passphrase), ("key", key)) if v is not None}
        if os.path.exists(os.path.join(path, "MANIFEST")):
            store = silt_memory.Store.join(path, **secret)
        else:
            store = silt_memory.Store.create(path, model_id, dims, **secret)
        return cls(store, **kwargs)

    @property
    def client(self) -> Any:
        return self._store

    def close(self) -> None:
        self._store.close()

    def _silt_ids(self, term: str) -> List[str]:
        return self._store.with_entity(term)

    def add(self, nodes: Sequence[BaseNode], **kwargs: Any) -> List[str]:
        for node in nodes:
            embedding = node.get_embedding()  # LlamaIndex embeds nodes before it adds them
            for old in self._silt_ids(_node_term(node.node_id)):  # the same node again replaces it
                self._store.delete(old)
            terms = [_node_term(node.node_id)] + ([_doc_term(node.ref_doc_id)] if node.ref_doc_id else [])
            provenance = json.dumps({"origin": "llama-index", "node": node_to_metadata_dict(node, remove_text=True, flat_metadata=False)})
            self._store.write(node.get_content(metadata_mode=MetadataMode.NONE), embedding, trust=self.trust, source_kind=SOURCES.index(self.source), provenance=provenance, entities=terms)
        self._store.flush()
        return [n.node_id for n in nodes]

    @staticmethod
    def _node(text: str, provenance: Optional[str]) -> BaseNode:
        node = metadata_dict_to_node(json.loads(provenance or "{}")["node"], text=text)
        return node

    def delete(self, ref_doc_id: str, **delete_kwargs: Any) -> None:
        for silt_id in self._silt_ids(_doc_term(ref_doc_id)):
            self._store.delete(silt_id)

    def get_nodes(self, node_ids: Optional[List[str]] = None, filters: Optional[MetadataFilters] = None) -> List[BaseNode]:
        if node_ids is None:
            raise NotImplementedError("Silt's LlamaIndex store gets nodes by id")
        out = []
        for node_id in node_ids:
            for silt_id in self._silt_ids(_node_term(node_id)):
                m = self._store.get(silt_id)
                if m is not None:
                    node = self._node(m["text"], m["provenance"])
                    if _keeps(node, filters):
                        out.append(node)
        return out

    def delete_nodes(self, node_ids: Optional[List[str]] = None, filters: Optional[MetadataFilters] = None, **delete_kwargs: Any) -> None:
        for node in self.get_nodes(node_ids, filters):
            for silt_id in self._silt_ids(_node_term(node.node_id)):
                self._store.delete(silt_id)

    def query(self, query: VectorStoreQuery, **kwargs: Any) -> VectorStoreQueryResult:
        k = query.similarity_top_k
        narrowed = bool(query.filters and query.filters.filters) or query.doc_ids or query.node_ids
        # filters are applied to a wider set of candidates, so k can still be met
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
            scores.append(h["score"])
            ids.append(node.node_id)
            if len(nodes) == k:
                break
        return VectorStoreQueryResult(nodes=nodes, similarities=scores, ids=ids)
