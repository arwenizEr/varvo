"""Silt as a LangChain vector store (docs/guide/frameworks.md).

Each document is a Silt memory. LangChain's document id is kept as an entity on it, so ids can be
chosen by the caller; adding a document with an id already there replaces it. Its metadata is
kept in the memory's provenance, as JSON.
"""
from __future__ import annotations

import json
import os
import uuid
from typing import Any, Iterable, List, Optional, Sequence, Tuple

import silt_memory
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import VectorStore

__all__ = ["SiltVectorStore", "SiltChatMessageHistory"]

ORIGIN = "langchain"


def _entity(doc_id: str) -> str:
    # hex keeps ids that differ only in case, spaces or punctuation apart
    return "lc:" + doc_id.encode().hex()


class SiltVectorStore(VectorStore):
    """A LangChain vector store over a Silt store.

    `SiltVectorStore.open(path, embedding)` opens the store at `path` (made if missing), as its
    owner, or as a guest if another program has it. Pass `passphrase=` or `key=` for an encrypted
    store, and `trust=` and `source=` for what the documents are (by default 2 and "agent": an
    agent's notes). Close it with `close()`.
    """

    def __init__(self, store: "silt_memory.Store", embedding: Embeddings, *, trust: int = 2, source: str = "agent", meaning_weight: Optional[float] = None):
        self.store, self._embedding = store, embedding
        self.trust, self.source_kind = trust, ["user", "agent", "tool", "web", "derived", "system"].index(source)
        self.meaning_weight = meaning_weight

    @classmethod
    def open(cls, path: str, embedding: Embeddings, *, model_id: str = "langchain", passphrase: Optional[str] = None, key: Optional[bytes] = None, **kwargs: Any) -> "SiltVectorStore":
        secret = {k: v for k, v in (("passphrase", passphrase), ("key", key)) if v is not None}
        if os.path.exists(os.path.join(path, "MANIFEST")):
            store = silt_memory.Store.join(path, **secret)
        else:
            store = silt_memory.Store.create(path, model_id, len(embedding.embed_query("dimension check")), **secret)
        return cls(store, embedding, **kwargs)

    def close(self) -> None:
        self.store.close()

    @property
    def embeddings(self) -> Embeddings:
        return self._embedding

    def _silt_ids(self, doc_id: str) -> List[str]:
        return self.store.with_entity(_entity(doc_id))

    def add_texts(self, texts: Iterable[str], metadatas: Optional[List[dict]] = None, *, ids: Optional[List[str]] = None, **kwargs: Any) -> List[str]:
        texts = list(texts)
        metadatas = metadatas or [{} for _ in texts]
        ids = [i if i is not None else str(uuid.uuid4()) for i in (ids or [None] * len(texts))]
        if not (len(texts) == len(metadatas) == len(ids)):
            raise ValueError("texts, metadatas and ids differ in length")
        vectors = self._embedding.embed_documents(texts)
        for text, meta, doc_id, vector in zip(texts, metadatas, ids, vectors):
            for old in self._silt_ids(doc_id):  # the same id again replaces it
                self.store.delete(old)
            provenance = json.dumps({"origin": ORIGIN, "id": doc_id, "metadata": meta})
            self.store.write(text, vector, trust=self.trust, source_kind=self.source_kind, provenance=provenance, entities=[_entity(doc_id)])
        self.store.flush()
        return ids

    @staticmethod
    def _document(text: str, provenance: Optional[str]) -> Document:
        p = json.loads(provenance or "{}")
        return Document(page_content=text, metadata=p.get("metadata", {}), id=p.get("id"))

    def similarity_search_with_score(self, query: str, k: int = 4, **kwargs: Any) -> List[Tuple[Document, float]]:
        return self._search(query, self._embedding.embed_query(query), k, kwargs.get("meaning_weight", self.meaning_weight))

    def similarity_search(self, query: str, k: int = 4, **kwargs: Any) -> List[Document]:
        return [d for d, _ in self.similarity_search_with_score(query, k, **kwargs)]

    def similarity_search_by_vector(self, embedding: List[float], k: int = 4, **kwargs: Any) -> List[Document]:
        return [d for d, _ in self._search("", embedding, k, 1.0)]  # no text: meaning only

    def _search(self, text: str, vector: List[float], k: int, meaning_weight: Optional[float]) -> List[Tuple[Document, float]]:
        hits = self.store.search(text, vector, k=k, meaning_weight=meaning_weight)
        return [(self._document(h["text"], h["provenance"]), h["score"]) for h in hits]

    def _select_relevance_score_fn(self):
        return lambda score: score  # Silt's scores are already 0 (unrelated) to 1

    def delete(self, ids: Optional[List[str]] = None, **kwargs: Any) -> Optional[bool]:
        if ids is None:
            raise ValueError("give the ids to delete")
        for doc_id in ids:
            for silt_id in self._silt_ids(doc_id):
                self.store.delete(silt_id)
        return True

    def get_by_ids(self, ids: Sequence[str], /) -> List[Document]:
        out = []
        for doc_id in ids:
            for silt_id in self._silt_ids(doc_id):
                m = self.store.get(silt_id)
                if m is not None:
                    out.append(self._document(m["text"], m["provenance"]))
        return out

    @classmethod
    def from_texts(cls, texts: List[str], embedding: Embeddings, metadatas: Optional[List[dict]] = None, *, ids: Optional[List[str]] = None, path: Optional[str] = None, **kwargs: Any) -> "SiltVectorStore":
        if path is None:
            raise ValueError("from_texts needs path=: the folder the Silt store lives in")
        vs = cls.open(path, embedding, **kwargs)
        vs.add_texts(texts, metadatas, ids=ids)
        return vs


from langchain_silt.chat import SiltChatMessageHistory  # noqa: E402
