"""Varvo as a LangChain vector store (docs/guide/frameworks.md).

Each document is a Varvo memory. LangChain's document id is kept as an entity on it, so ids can be
chosen by the caller; adding a document with an id already there replaces it. Its metadata is
kept in the memory's provenance, as JSON.
"""
from __future__ import annotations

import json
import os
import uuid
from typing import Any, Iterable, List, Optional, Sequence, Tuple

import varvo
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import VectorStore

__all__ = ["VarvoVectorStore", "VarvoChatMessageHistory"]

ORIGIN = "langchain"


def _entity(doc_id: str) -> str:
    # hex keeps ids that differ only in case, spaces or punctuation apart
    return "lc:" + doc_id.encode().hex()


class VarvoVectorStore(VectorStore):
    """A LangChain vector store over a Varvo store.

    `VarvoVectorStore.open(path, embedding)` opens the store at `path` (made if missing), as its
    owner, or as a guest if another program has it. Pass `passphrase=` or `key=` for an encrypted
    store, and `trust=` and `source=` for what the documents are (by default 2 and "agent": an
    agent's notes). Close it with `close()`.
    """

    def __init__(self, store: "varvo.Store", embedding: Embeddings, *, trust: int = 2, source: str = "agent", meaning_weight: Optional[float] = None):
        self.store, self._embedding = store, embedding
        self.trust, self.source_kind = trust, ["user", "agent", "tool", "web", "derived", "system"].index(source)
        self.meaning_weight = meaning_weight

    @classmethod
    def open(cls, path: str, embedding: Embeddings, *, model_id: str = "langchain", passphrase: Optional[str] = None, key: Optional[bytes] = None, **kwargs: Any) -> "VarvoVectorStore":
        secret = {k: v for k, v in (("passphrase", passphrase), ("key", key)) if v is not None}
        if os.path.exists(os.path.join(path, "MANIFEST")):
            store = varvo.Store.join(path, **secret)
        else:
            store = varvo.Store.create(path, model_id, len(embedding.embed_query("dimension check")), **secret)
        return cls(store, embedding, **kwargs)

    def close(self) -> None:
        self.store.close()

    @property
    def embeddings(self) -> Embeddings:
        return self._embedding

    def _varvo_ids(self, doc_id: str) -> List[str]:
        return self.store.with_entity(_entity(doc_id))

    def add_texts(self, texts: Iterable[str], metadatas: Optional[List[dict]] = None, *, ids: Optional[List[str]] = None, **kwargs: Any) -> List[str]:
        texts = list(texts)
        metadatas = metadatas or [{} for _ in texts]
        given = ids or [None] * len(texts)
        ids = [i if i is not None else str(uuid.uuid4()) for i in given]
        if not (len(texts) == len(metadatas) == len(ids)):
            raise ValueError("texts, metadatas and ids differ in length")
        if len(set(ids)) < len(ids):
            raise ValueError("an id appears twice in one call")
        # an id made here is new: only the caller's ids can replace kept documents
        old = {doc_id: self._varvo_ids(doc_id) for doc_id, g in zip(ids, given) if g is not None}
        for doc_id, varvo_ids in old.items():  # checked before anything is written
            for v in varvo_ids:
                m = self.store.get(v)
                if m is not None and m["trust"] > self.trust:
                    raise ValueError(f"Trust: document {doc_id!r} is kept at trust {m['trust']}; this store writes at {self.trust}, so it may not replace it")
        vectors = self._embedding.embed_documents(texts)
        for text, meta, doc_id, vector in zip(texts, metadatas, ids, vectors):
            provenance = json.dumps({"origin": ORIGIN, "id": doc_id, "metadata": meta})
            self.store.write(text, vector, trust=self.trust, source_kind=self.source_kind, provenance=provenance, entities=[_entity(doc_id)])
        self.store.flush()
        for varvo_ids in old.values():  # the same id again replaces it, once the new one is written
            for v in varvo_ids:
                self.store.delete(v)
        return ids

    @staticmethod
    def _document(text: str, provenance: Optional[str]) -> Document:
        p = json.loads(provenance or "{}")
        return Document(page_content=text, metadata=p.get("metadata", {}), id=p.get("id"))

    def similarity_search_with_score(self, query: str, k: int = 4, filter: Optional[dict] = None, **kwargs: Any) -> List[Tuple[Document, float]]:
        return self._search(query, self._embedding.embed_query(query), k, kwargs.get("meaning_weight", self.meaning_weight), filter)

    def similarity_search(self, query: str, k: int = 4, filter: Optional[dict] = None, **kwargs: Any) -> List[Document]:
        return [d for d, _ in self.similarity_search_with_score(query, k, filter, **kwargs)]

    def similarity_search_by_vector(self, embedding: List[float], k: int = 4, filter: Optional[dict] = None, **kwargs: Any) -> List[Document]:
        return [d for d, _ in self._search("", embedding, k, 1.0, filter)]  # no text: meaning only

    def _search(self, text: str, vector: List[float], k: int, meaning_weight: Optional[float], filter: Optional[dict] = None) -> List[Tuple[Document, float]]:
        # a filter keeps documents whose metadata has every key at the given value, from a wider set of hits
        hits = self.store.search(text, vector, k=k * 8 if filter else k, meaning_weight=meaning_weight)
        docs = [(self._document(h["text"], h["provenance"]), h["similarity"]) for h in hits]
        if filter:
            docs = [(d, s) for d, s in docs if all(d.metadata.get(key) == want for key, want in filter.items())]
        return docs[:k]

    def _select_relevance_score_fn(self):
        return lambda score: max(0.0, score)  # the cosine similarity of the query and the document

    def delete(self, ids: Optional[List[str]] = None, **kwargs: Any) -> Optional[bool]:
        if ids is None:
            raise ValueError("give the ids to delete")
        for doc_id in ids:
            for varvo_id in self._varvo_ids(doc_id):
                self.store.delete(varvo_id)
        return True

    def get_by_ids(self, ids: Sequence[str], /) -> List[Document]:
        out = []
        for doc_id in ids:
            for varvo_id in self._varvo_ids(doc_id):
                m = self.store.get(varvo_id)
                if m is not None:
                    out.append(self._document(m["text"], m["provenance"]))
        return out

    @classmethod
    def from_texts(cls, texts: List[str], embedding: Embeddings, metadatas: Optional[List[dict]] = None, *, ids: Optional[List[str]] = None, path: Optional[str] = None, **kwargs: Any) -> "VarvoVectorStore":
        if path is None:
            raise ValueError("from_texts needs path=: the folder the Varvo store lives in")
        vs = cls.open(path, embedding, **kwargs)
        vs.add_texts(texts, metadatas, ids=ids)
        return vs


from langchain_varvo.chat import VarvoChatMessageHistory  # noqa: E402
