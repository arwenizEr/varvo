"""VarvoChatStore: LlamaIndex's chat store over Varvo sessions, every method, kept across a reopen."""
import hashlib
import tempfile

from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.core.llms import ChatMessage, MessageRole
from llama_index.core.memory import ChatMemoryBuffer

from llama_index.storage.chat_store.varvo import VarvoChatStore


class HashEmbedding(BaseEmbedding):
    def _vec(self, text):
        return [b / 255 - 0.5 for b in hashlib.sha256(text.encode()).digest()[:8]]

    def _get_text_embedding(self, text):
        return self._vec(text)

    def _get_query_embedding(self, query):
        return self._vec(query)

    async def _aget_query_embedding(self, query):
        return self._vec(query)


def test_every_chat_store_method():
    path = tempfile.mkdtemp() + "/s"
    cs = VarvoChatStore.open(path, HashEmbedding(), passphrase="chat phrase")
    msgs = [ChatMessage(role=MessageRole.USER, content="I live in Porto"), ChatMessage(role=MessageRole.ASSISTANT, content="Noted."), ChatMessage(role=MessageRole.USER, content="And I like tea")]
    cs.set_messages("u1", msgs)
    cs.add_message("u2", ChatMessage(role=MessageRole.USER, content="hi"))
    assert [m.content for m in cs.get_messages("u1")] == ["I live in Porto", "Noted.", "And I like tea"]
    assert cs.get_messages("u1")[1].role == MessageRole.ASSISTANT
    assert sorted(cs.get_keys()) == ["u1", "u2"]
    assert cs.delete_message("u1", 1).content == "Noted."
    assert cs.delete_last_message("u1").content == "And I like tea"
    assert [m.content for m in cs.get_messages("u1")] == ["I live in Porto"]
    assert cs.delete_message("u1", 5) is None
    cs.close()
    cs = VarvoChatStore.open(path, HashEmbedding(), passphrase="chat phrase")
    assert [m.content for m in cs.get_messages("u1")] == ["I live in Porto"], "kept across a reopen"
    assert [m.content for m in cs.delete_messages("u2")] == ["hi"]
    assert cs.get_keys() == ["u1"] and cs.delete_messages("u2") is None
    # as LlamaIndex's memory uses it
    mem = ChatMemoryBuffer.from_defaults(chat_store=cs, chat_store_key="u3")
    mem.put(ChatMessage(role=MessageRole.USER, content="remember the code 4471"))
    assert [m.content for m in mem.get()] == ["remember the code 4471"]
    cs.close()
