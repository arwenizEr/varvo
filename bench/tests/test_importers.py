"""Importers from other tools: run with bench/.venv/bin/python bench/tests/test_importers.py"""
import hashlib, json, tempfile
import silt_memory
from silt_memory import importers


def embed(texts):
    return [[b / 255 - 0.5 for b in hashlib.sha256(t.encode()).digest()[:8]] for t in texts]


def main():
    s = silt_memory.Store.create(tempfile.mkdtemp() + "/s", "m", 8)
    # Mem0
    mem0 = {"results": [{"id": "m1", "memory": "Prefers green tea", "user_id": "alice", "created_at": "2025-01-02T03:04:05Z", "metadata": {"category": "food"}}, {"id": "m2", "memory": "Lives in Porto", "user_id": "alice"}, {"id": "m3", "memory": ""}]}
    ids = importers.from_mem0(s, mem0, embed)
    assert len(ids) == 2, ids
    m = s.get(ids[0])
    p = json.loads(m["provenance"])
    assert m["text"] == "Prefers green tea" and m["trust"] == 2 and m["source"] == "derived" and p["origin"] == "mem0" and p["id"] == "m1" and p["created_at"] == "2025-01-02T03:04:05Z"
    assert sorted(s.with_entity("user_id:alice")) == sorted(ids)
    # a ChatGPT export: the branch to current_node, in order
    chatgpt = [{"id": "c1", "title": "Trip", "current_node": "n3", "mapping": {
        "n0": {"message": None, "parent": None},
        "n1": {"message": {"author": {"role": "user"}, "content": {"parts": ["Book me a flight to Oslo"]}, "create_time": 1}, "parent": "n0"},
        "nx": {"message": {"author": {"role": "assistant"}, "content": {"parts": ["(an abandoned branch)"]}}, "parent": "n1"},
        "n2": {"message": {"author": {"role": "assistant"}, "content": {"parts": ["Which day?"]}, "create_time": 2}, "parent": "n1"},
        "n3": {"message": {"author": {"role": "user"}, "content": {"parts": ["Friday"]}, "create_time": 3}, "parent": "n2"}}}]
    claude = [{"uuid": "k1", "name": "Plants", "chat_messages": [{"sender": "human", "text": "My fern is drooping"}, {"sender": "assistant", "text": "Water it less often."}]}]
    ids = importers.from_conversations(s, chatgpt + claude, embed)
    assert len(ids) == 5, ids
    trip = s.replay(importers._session("conversations", "chatgpt-export:c1"))
    assert [t for _, t, _ in trip] == ["Book me a flight to Oslo", "Which day?", "Friday"], trip
    assert [tr for _, _, tr in trip] == [3, 2, 3], "your words above the assistant's"
    plants = s.replay(importers._session("conversations", "claude-export:k1"))
    assert [t for _, t, _ in plants] == ["My fern is drooping", "Water it less often."]
    # plain records
    ids = importers.from_records(s, [{"text": "a note", "source": "user", "trust": 3}, {"text": "  "}], embed)
    assert len(ids) == 1 and s.get(ids[0])["trust"] == 3
    s.close()
    print("ok")


if __name__ == "__main__":
    main()
