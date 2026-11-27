"""Silt as a LangChain chat message history (docs/guide/frameworks.md): a conversation is a Silt
session, each message a memory in it, found again in order by `replay`, and by meaning by recall."""
from __future__ import annotations

import hashlib
import json
import os
from typing import Any, List, Optional, Sequence

import silt_memory
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.embeddings import Embeddings
from langchain_core.messages import BaseMessage, message_to_dict, messages_from_dict

# Silt's source and trust for each message type: what the user says outranks the model
ROLES = {"human": (0, 3), "ai": (1, 2), "system": (5, 3), "tool": (2, 1), "function": (2, 1), "chat": (1, 2)}


def session_number(session_id: str) -> int:
    """The Silt session a LangChain session id maps to: 63 bits of its SHA-256, never 0."""
    return (int.from_bytes(hashlib.sha256(b"langchain:" + session_id.encode()).digest()[:8], "little") & (2**63 - 1)) or 1


class SiltChatMessageHistory(BaseChatMessageHistory):
    """The messages of one session, kept in a Silt store.

    `SiltChatMessageHistory.open(path, session_id, embedding)` opens the store at `path` (made if
    missing), as owner or guest; `passphrase=` or `key=` for an encrypted one. Or pass an open
    `silt_memory.Store` as `store`. For `RunnableWithMessageHistory`, give it
    `lambda sid: SiltChatMessageHistory(store, sid, embedding)`.
    """

    def __init__(self, store: "silt_memory.Store", session_id: str, embedding: Embeddings):
        self.store, self.session_id, self.embedding = store, session_id, embedding
        self.session = session_number(session_id)

    @classmethod
    def open(cls, path: str, session_id: str, embedding: Embeddings, *, model_id: str = "langchain", passphrase: Optional[str] = None, key: Optional[bytes] = None) -> "SiltChatMessageHistory":
        secret = {k: v for k, v in (("passphrase", passphrase), ("key", key)) if v is not None}
        if os.path.exists(os.path.join(path, "MANIFEST")):
            store = silt_memory.Store.join(path, **secret)
        else:
            store = silt_memory.Store.create(path, model_id, len(embedding.embed_query("dimension check")), **secret)
        return cls(store, session_id, embedding)

    @property
    def messages(self) -> List[BaseMessage]:  # type: ignore[override]
        out = []
        for memory_id, _, _ in self.store.replay(self.session):
            m = self.store.get(memory_id)
            if m is not None:
                out.append(messages_from_dict([json.loads(m["provenance"])["message"]])[0])
        return out

    def add_messages(self, messages: Sequence[BaseMessage]) -> None:
        texts = [m.content if isinstance(m.content, str) else json.dumps(m.content) for m in messages]
        vectors = self.embedding.embed_documents(texts)
        for m, text, vector in zip(messages, texts, vectors):
            source_kind, trust = ROLES.get(m.type, (1, 2))
            provenance = json.dumps({"origin": "langchain", "session": self.session_id, "message": message_to_dict(m)})
            self.store.write(text, vector, trust=trust, source_kind=source_kind, provenance=provenance, session_no=self.session, memory_class="episode")
        self.store.flush()

    def clear(self) -> None:
        for memory_id, _, _ in self.store.replay(self.session):
            self.store.delete(memory_id)
