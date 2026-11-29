"""VarvoChatMessageHistory: messages in order, roles and trust kept, sessions apart, cleared, and
driving RunnableWithMessageHistory."""
import json
import tempfile

from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableLambda
from langchain_core.runnables.history import RunnableWithMessageHistory

from langchain_varvo import VarvoChatMessageHistory


def test_a_session_keeps_its_messages_in_order_with_their_roles():
    path, emb = tempfile.mkdtemp() + "/s", DeterministicFakeEmbedding(size=8)
    h = VarvoChatMessageHistory.open(path, "alice", emb)
    h.add_messages([SystemMessage("answer briefly"), HumanMessage("I live in Porto"), AIMessage("Noted: Porto.")])
    other = VarvoChatMessageHistory(h.store, "bob", emb)
    other.add_messages([HumanMessage("I live in Oslo")])
    assert [type(m).__name__ for m in h.messages] == ["SystemMessage", "HumanMessage", "AIMessage"]
    assert [m.content for m in h.messages] == ["answer briefly", "I live in Porto", "Noted: Porto."]
    assert [m.content for m in other.messages] == ["I live in Oslo"], "sessions apart"
    # what the user said is trusted more than what the model said
    hits = h.store.search("Porto", emb.embed_query("I live in Porto"), k=5)
    trust = {x["text"]: x["trust"] for x in hits}
    assert trust["I live in Porto"] == 3 and trust["Noted: Porto."] == 2
    h.store.close()
    # reopened: still there
    h = VarvoChatMessageHistory.open(path, "alice", emb)
    assert len(h.messages) == 3
    h.clear()
    assert h.messages == [] and [m.content for m in VarvoChatMessageHistory(h.store, "bob", emb).messages] == ["I live in Oslo"]
    h.store.close()


def test_runnable_with_message_history_keeps_the_conversation():
    path, emb = tempfile.mkdtemp() + "/s", DeterministicFakeEmbedding(size=8)
    store = VarvoChatMessageHistory.open(path, "x", emb).store
    seen = []

    def model(messages):
        seen.append([m.content for m in messages])
        return AIMessage(f"reply {len(messages)}")

    chain = RunnableWithMessageHistory(RunnableLambda(model), lambda sid: VarvoChatMessageHistory(store, sid, emb))
    cfg = {"configurable": {"session_id": "conv-1"}}
    chain.invoke([HumanMessage("hello")], config=cfg)
    chain.invoke([HumanMessage("again")], config=cfg)
    assert seen[1] == ["hello", "reply 1", "again"], seen
    assert [m.content for m in VarvoChatMessageHistory(store, "conv-1", emb).messages] == ["hello", "reply 1", "again", "reply 3"]
    store.close()
