# Agent frameworks

Small packages, for LangChain and LlamaIndex, that put Varvo behind a framework's own interfaces, for documents (vector stores) and for conversations (chat histories),, so a program written for that framework uses Varvo without changes. Each lives in `adapters/` and depends on the `varvo` Python package.

## LangChain: `langchain-varvo`

A LangChain `VectorStore`, so retrievers, chains and agents can use a Varvo store. It passes LangChain's own standard vector store tests (`langchain-tests`), sync and async.

```bash
pip install ./crates/varvo-py ./adapters/langchain-varvo     # needs Rust to build varvo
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

### Chat history: `VarvoChatMessageHistory`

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

## LlamaIndex: `llama-index-vector-stores-varvo`

A LlamaIndex vector store, so a `VectorStoreIndex`, its retrievers and query engines can keep their nodes in a Varvo store.

```bash
pip install ./crates/varvo-py ./adapters/llama-index-vector-stores-varvo
```

```python
from llama_index.core import Document, StorageContext, VectorStoreIndex
from llama_index.vector_stores.varvo import VarvoVectorStore

store = VarvoVectorStore.open("/tmp/li-store", 384, trust=3, source="user")   # 384: your embedding model's dimensions
index = VectorStoreIndex.from_documents([Document(text="The office is in Porto.", doc_id="office")], storage_context=StorageContext.from_defaults(vector_store=store), embed_model=my_embed_model)
nodes = index.as_retriever(similarity_top_k=3).retrieve("where is the office?")
store.close()
```

| Call | What it does |
| --- | --- |
| `VarvoVectorStore.open(path, dims, *, model_id="llama-index", passphrase=None, key=None, trust=2, source="agent")` | Opens the store at `path`, made if missing for embeddings of `dims` numbers; as a guest if another program has it. `passphrase` or `key` for an encrypted store; `trust` and `source` say what the nodes are |
| `add(nodes)` | Adds embedded nodes (LlamaIndex embeds them first). A node id that is already there is replaced, once the new one is written. Refused (`ValueError`) for a node kept at a higher trust than this store writes at, and for a node id given twice in one call |
| `query(VectorStoreQuery)` | The `similarity_top_k` best nodes by meaning, and exact words when there is a query string; it needs the query's embedding. `similarities` are cosines (1 the same), so `SimilarityPostprocessor` cutoffs work. Metadata filters with `==` and `!=` (and, or, not) and `doc_ids` and `node_ids` narrow it; other operators raise `NotImplementedError` |
| `delete(ref_doc_id)` | Deletes every node of that source document |
| `get_nodes(node_ids, filters=None)`, `delete_nodes(node_ids, filters=None)` | Nodes by id |
| `client` | The `varvo.Store`, for everything else |
| `close()` | Closes the store |

Each node is one Varvo memory, its node id and source document id kept as entities, and the node itself (metadata, relationships) as LlamaIndex's own node dict in the provenance.

### Chat store: `VarvoChatStore`

LlamaIndex's chat store, for `ChatMemoryBuffer` and chat engines, in the same package (`llama_index.storage.chat_store.varvo`). Each key's conversation is a Varvo session, each message a memory, with the user's at trust 3 and the assistant's at 2. The keys in use are a named state in the store (compare-and-swap, so two programs can share it).

```python
from llama_index.core.memory import ChatMemoryBuffer
from llama_index.storage.chat_store.varvo import VarvoChatStore

chat_store = VarvoChatStore.open("/tmp/li-chat", my_embed_model)
memory = ChatMemoryBuffer.from_defaults(chat_store=chat_store, chat_store_key="alice")
```

| Call | What it does |
| --- | --- |
| `VarvoChatStore.open(path, embed_model, *, model_id="llama-index", passphrase=None, key=None)` | Opens the store at `path` (made if missing); `embed_model` embeds each message, so recall finds it by meaning too |
| `set_messages`, `get_messages`, `add_message`, `delete_messages`, `delete_message`, `delete_last_message`, `get_keys` | LlamaIndex's interface, by key |
| `client`, `close()` | The `varvo.Store`; closing it |

**Opened as a guest** (another program owns the store), search finds a document at once, but looking one up by id (`get_by_ids`, `get_nodes`, `delete`, replacing it, a chat's messages) sees it only once the owner has applied it, about 100 ms later (API, "Store::join").

## Testing an adapter

```bash
uv pip install --python bench/.venv/bin/python -e "adapters/langchain-varvo[test]"
bench/.venv/bin/python -m pytest -q adapters/langchain-varvo/tests
uv pip install --python bench/.venv/bin/python -e "adapters/llama-index-vector-stores-varvo[test]"
bench/.venv/bin/python -m pytest -q adapters/llama-index-vector-stores-varvo/tests
```
