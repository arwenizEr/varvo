"""Bringing memories from other tools into a Varvo store (docs/guide/api.md, "Importers").

Other tools' exports rarely hold embeddings in your model's space, so each importer embeds with
`embed(texts) -> list of vectors`, the model the store was made with. Each memory's provenance
says where it came from, with the original id and time; Varvo's own creation time is the import's.
Every importer returns the new memory ids, and makes them durable before it returns.
"""
import hashlib
import json

SOURCES = {"user": 0, "agent": 1, "tool": 2, "web": 3, "derived": 4, "system": 5}


def _batched(items, size=256):
    for i in range(0, len(items), size):
        yield items[i:i + size]


def _session(origin, conversation_id):
    """A conversation's Varvo session: 63 bits of a SHA-256, never 0."""
    return (int.from_bytes(hashlib.sha256(f"{origin}:{conversation_id}".encode()).digest()[:8], "little") & (2**63 - 1)) or 1


def from_records(store, records, embed, origin="import", trust=2, source="derived"):
    """Plain records: dicts with `text`, and optionally `id`, `created_at`, `metadata`, `source`,
    `trust`, `session` (any hashable: messages of one session replay in order), `entities`."""
    records = [r for r in records if (r.get("text") or "").strip()]
    ids = []
    for batch in _batched(records):
        vectors = embed([r["text"] for r in batch])
        for r, v in zip(batch, vectors):
            prov = {"origin": origin, **{k: r[k] for k in ("id", "created_at", "metadata") if r.get(k) is not None}}
            ids.append(store.write(
                r["text"], list(map(float, v)),
                trust=int(r.get("trust", trust)), source_kind=SOURCES[r.get("source", source)],
                provenance=json.dumps(prov, default=str),
                session_no=_session(origin, r["session"]) if r.get("session") is not None else 0,
                entities=list(r.get("entities", [])),
            ))
    store.flush()
    return ids


def from_mem0(store, export, embed, trust=2):
    """Mem0's `memory.get_all(...)`: a list, or a dict with `results`, of items with `memory`, and
    optionally `id`, `metadata`, `user_id`, `agent_id`, `created_at`. Mem0's memories are facts a
    model extracted, so they come in as derived, at `trust` 2 by default; the user and agent ids
    become entities, so `with_entity` finds each one's memories."""
    items = export.get("results", []) if isinstance(export, dict) else export
    records = [{
        "text": m.get("memory", ""), "id": m.get("id"), "created_at": m.get("created_at"),
        "metadata": {k: m[k] for k in ("metadata", "user_id", "agent_id", "run_id") if m.get(k) is not None} or None,
        "entities": [f"{k}:{m[k]}" for k in ("user_id", "agent_id") if m.get(k)],
    } for m in items]
    return from_records(store, records, embed, origin="mem0", trust=trust, source="derived")


def _chatgpt_messages(conv):
    """A ChatGPT conversation's messages in order: the branch that ends at `current_node`."""
    mapping, node, out = conv.get("mapping", {}), conv.get("current_node"), []
    while node:
        n = mapping.get(node, {})
        m = n.get("message")
        if m and m.get("author", {}).get("role") in ("user", "assistant"):
            parts = (m.get("content") or {}).get("parts") or []
            text = "\n".join(p for p in parts if isinstance(p, str)).strip()
            if text:
                out.append((m["author"]["role"], text, m.get("create_time")))
        node = n.get("parent")
    return out[::-1]


def from_conversations(store, export, embed):
    """A ChatGPT or Claude data export's `conversations.json` (a list of conversations). Each
    conversation is a session, so `replay` gives it back in order; your messages are trust 3, the
    assistant's trust 2, so the model's words never outrank yours. Claude's has `chat_messages`
    (`sender` "human" or "assistant", `text`); ChatGPT's has `mapping` and `current_node`."""
    records = []
    for conv in export:
        cid = conv.get("uuid") or conv.get("id") or conv.get("conversation_id") or conv.get("title", "")
        if "chat_messages" in conv:
            origin = "claude-export"
            msgs = [("user" if m.get("sender") == "human" else "assistant", (m.get("text") or "").strip(), m.get("created_at")) for m in conv["chat_messages"]]
        else:
            origin = "chatgpt-export"
            msgs = _chatgpt_messages(conv)
        for role, text, when in msgs:
            if text:
                records.append({
                    "text": text, "created_at": when, "session": f"{origin}:{cid}",
                    "metadata": {"conversation": cid, "title": conv.get("title") or conv.get("name"), "role": role},
                    "source": "user" if role == "user" else "agent", "trust": 3 if role == "user" else 2,
                })
    return from_records(store, records, embed, origin="conversations")
