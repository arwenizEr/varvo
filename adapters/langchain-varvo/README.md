# langchain-varvo

[Varvo](https://pypi.org/project/varvo/) is a disk-native memory system for AI agents: one store on an ordinary filesystem, with recall by meaning and exact words, fading, trust rules and sessions.

A LangChain `VectorStore`, so retrievers, chains and agents can use a Varvo store. It passes LangChain's own standard vector store tests (`langchain-tests`), sync and async.

```bash
pip install langchain-varvo
```

```python
from langchain_varvo import VarvoVectorStore
from langchain_openai import OpenAIEmbeddings  # or any LangChain Embeddings

store = VarvoVectorStore.open("/tmp/lc-store", OpenAIEmbeddings(), trust=3, source="user")
store.add_texts(["The user prefers green tea", "The office is in Porto"], [{"topic": "drink"}, {"topic": "place"}], ids=["tea", "office"])
retriever = store.as_retriever(search_kwargs={"k": 3})
docs = retriever.invoke("what does the user drink?")
store.close()
```

| Call | What it does |
| --- | --- |
| `VarvoVectorStore.open(path, embedding, *, model_id="langchain", passphrase=None, key=None, trust=2, source="agent", meaning_weight=None)` | Opens the store at `path`, made if missing with `embedding`'s dimensions; as a guest if another program has it. `passphrase` or `key` for an encrypted store. `trust` and `source` say what the documents are, for Varvo's trust rules (by default an agent's notes). `meaning_weight` 0 to 1 weighs meaning against exact words (by default the store's setting) |
| `VarvoVectorStore.from_texts(texts, embedding, metadatas=None, *, ids=None, path=...)` | Opens the store at `path` and adds the texts |
| `add_texts(texts, metadatas=None, *, ids=None)`, `add_documents(documents, ids=None)` | Adds documents and returns their ids. An id you give that is already there replaces that document, once the new one is written; without ids, new ones are made. Refused (`ValueError`) for a document kept at a higher trust than this store writes at, and for an id given twice in one call |
| `similarity_search(query, k=4, filter=None)`, `similarity_search_with_score(query, k=4, filter=None)`, `similarity_search_by_vector(embedding, k=4, filter=None)` | The `k` best documents by meaning and exact words. The score is the cosine similarity of query and document (1 the same), so `score_threshold` works. `filter={"topic": "drink"}` keeps documents whose metadata has every key at that value |
| `similarity_search_by_vector(embedding, k=4)` | By meaning only |
| `get_by_ids(ids)`, `delete(ids)` | Documents by id; deleting hides them at once, and the store's next sleep removes them from every file |
| `as_retriever(...)` | LangChain's retriever, from `VectorStore` |
| `close()` | Closes the store |

- Each document is one Varvo memory. Its id is kept as an entity on the memory (`lc:` and the id in hex), and its metadata in the memory's provenance as JSON, so both come back exactly.
- What Varvo does underneath still applies: memories fade (with a helper model), trust rules hold, recall mixes meaning and exact words, and `store.store` is the `varvo.Store` for everything else (sleep, snapshot, the brief).

## Chat history: `VarvoChatMessageHistory`

A conversation's messages, for `RunnableWithMessageHistory` and anything else that takes a `BaseChatMessageHistory`. Each session is a Varvo session (its number is 63 bits of the SHA-256 of the session id), each message a memory in it: `replay` gives them back in order, and they are found by meaning like any memory. What the user said is kept with trust 3, what the model said with trust 2, so a model's reply can't overwrite the user's own words.

```python
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_varvo import VarvoChatMessageHistory

history = VarvoChatMessageHistory.open("/tmp/lc-chat", "first", my_embeddings)  # opens or makes the store
chain = RunnableWithMessageHistory(my_chain, lambda sid: VarvoChatMessageHistory(history.store, sid, my_embeddings))
chain.invoke({"input": "I live in Porto"}, config={"configurable": {"session_id": "alice"}})
```

| Call | What it does |
| --- | --- |
| `VarvoChatMessageHistory.open(path, session_id, embedding, *, model_id="langchain", passphrase=None, key=None)` | Opens the store at `path` (made if missing) and one session of it |
| `VarvoChatMessageHistory(store, session_id, embedding)` | One session of an open `varvo.Store` |
| `messages`, `add_messages(messages)`, `clear()` | LangChain's interface: the session's messages in order; add some (embedded with `embedding`); delete them all (gone from every file after the store's next sleep) |

License: Apache-2.0.
