"""Varvo as a LlamaIndex chat store (docs/guide/frameworks.md): each key's conversation is a Varvo
session, each message a memory in it, in order by `replay` and searchable by meaning."""
from __future__ import annotations

import hashlib
import json
import os
from typing import Any, List, Optional

import varvo
from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.core.bridge.pydantic import PrivateAttr
from llama_index.core.llms import ChatMessage
from llama_index.core.storage.chat_store.base import BaseChatStore

__all__ = ["VarvoChatStore"]

KEYS = "llama-index chat keys"  # a named state: the keys in use, as a JSON list
ROLES = {"user": (0, 3), "assistant": (1, 2), "system": (5, 3), "tool": (2, 1), "function": (2, 1)}


def session_number(key: str) -> int:
    """The Varvo session a chat key maps to: 63 bits of its SHA-256, never 0."""
    return (int.from_bytes(hashlib.sha256(b"llama-index:" + key.encode()).digest()[:8], "little") & (2**63 - 1)) or 1


class VarvoChatStore(BaseChatStore):
    """Chat histories in a Varvo store. `VarvoChatStore.open(path, embed_model)` opens the store at
    `path` (made if missing), as owner or guest; `passphrase=` or `key=` for an encrypted one.
    `embed_model` embeds each message, so recall finds it by meaning too."""

    _store: Any = PrivateAttr()
    _embed: Any = PrivateAttr()

    def __init__(self, store: "varvo.Store", embed_model: BaseEmbedding, **kwargs: Any):
        super().__init__(**kwargs)
        self._store, self._embed = store, embed_model

    @classmethod
    def class_name(cls) -> str:
        return "VarvoChatStore"

    @classmethod
    def open(cls, path: str, embed_model: BaseEmbedding, *, model_id: str = "llama-index", passphrase: Optional[str] = None, key: Optional[bytes] = None) -> "VarvoChatStore":
        secret = {k: v for k, v in (("passphrase", passphrase), ("key", key)) if v is not None}
        if os.path.exists(os.path.join(path, "MANIFEST")):
            store = varvo.Store.join(path, **secret)
        else:
            store = varvo.Store.create(path, model_id, len(embed_model.get_text_embedding("dimension check")), **secret)
        return cls(store, embed_model)

    @property
    def client(self) -> Any:
        return self._store

    def close(self) -> None:
        self._store.close()

    def _ids(self, key: str) -> List[str]:
        return [m[0] for m in self._store.replay(session_number(key))]

    def _keys(self) -> tuple:
        got = self._store.get_state(KEYS)
        return (json.loads(got[0]), got[1]) if got else ([], None)

    def _note_key(self, key: str, present: bool) -> None:
        for _ in range(8):  # compare and swap: another program may change it meanwhile
            keys, version = self._keys()
            if (key in keys) == present:
                return
            keys = sorted(set(keys) | {key}) if present else [k for k in keys if k != key]
            try:
                self._store.put_state(KEYS, json.dumps(keys), [1.0] + [0.0] * (self._store.model()[1] - 1), expected=version)
                return
            except RuntimeError as e:
                if "Stale" not in str(e):
                    raise
        raise RuntimeError("the chat keys changed too often to update")

    def _message(self, memory_id: str) -> Optional[ChatMessage]:
        m = self._store.get(memory_id)
        return ChatMessage.model_validate(json.loads(m["provenance"])["message"]) if m else None

    def _write(self, key: str, message: ChatMessage, embedding: List[float]) -> None:
        source_kind, trust = ROLES.get(str(message.role.value), (1, 2))
        provenance = json.dumps({"origin": "llama-index", "chat": key, "message": message.model_dump(mode="json")})
        self._store.write(message.content or "", embedding, trust=trust, source_kind=source_kind, provenance=provenance, session_no=session_number(key), memory_class="episode")

    def add_message(self, key: str, message: ChatMessage) -> None:
        self._write(key, message, self._embed.get_text_embedding(message.content or " "))
        self._store.flush()
        self._note_key(key, True)

    def set_messages(self, key: str, messages: List[ChatMessage]) -> None:
        self.delete_messages(key)
        if not messages:
            return
        # one embedding batch and one flush for the whole conversation, in order
        vecs = self._embed.get_text_embedding_batch([m.content or " " for m in messages])
        for m, v in zip(messages, vecs):
            self._write(key, m, v)
        self._store.flush()
        self._note_key(key, True)

    def get_messages(self, key: str) -> List[ChatMessage]:
        return [m for m in (self._message(i) for i in self._ids(key)) if m is not None]

    def delete_messages(self, key: str) -> Optional[List[ChatMessage]]:
        ids = self._ids(key)
        if not ids:
            return None
        gone = [self._message(i) for i in ids]
        for i in ids:
            self._store.delete(i)
        self._note_key(key, False)
        return [m for m in gone if m is not None]

    def delete_message(self, key: str, idx: int) -> Optional[ChatMessage]:
        ids = self._ids(key)
        if not 0 <= idx < len(ids):
            return None
        gone = self._message(ids[idx])
        self._store.delete(ids[idx])
        if len(ids) == 1:
            self._note_key(key, False)
        return gone

    def delete_last_message(self, key: str) -> Optional[ChatMessage]:
        return self.delete_message(key, len(self._ids(key)) - 1)

    def get_keys(self) -> List[str]:
        return self._keys()[0]
