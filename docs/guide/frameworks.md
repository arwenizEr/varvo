# Agent frameworks

Small packages, for LangChain and LlamaIndex, that put Silt behind a framework's own interface, so a program written for that framework uses Silt without changes. Each lives in `adapters/` and depends on the `silt-memory` Python package.

## LangChain: `langchain-silt`

A LangChain `VectorStore`, so retrievers, chains and agents can use a Silt store. It passes LangChain's own standard vector store tests (`langchain-tests`), sync and async.

```bash
pip install ./crates/silt-py ./adapters/langchain-silt     # needs Rust to build silt-memory
```

```python
from langchain_silt import SiltVectorStore
from langchain_openai import OpenAIEmbeddings  # or any LangChain Embeddings

store = SiltVectorStore.open("/tmp/lc-store", OpenAIEmbeddings(), trust=3, source="user")
store.add_texts(["The user prefers green tea", "The office is in Porto"], [{"topic": "drink"}, {"topic": "place"}], ids=["tea", "office"])
retriever = store.as_retriever(search_kwargs={"k": 3})
docs = retriever.invoke("what does the user drink?")
store.close()
```

| Call | What it does |
| --- | --- |
| `SiltVectorStore.open(path, embedding, *, model_id="langchain", passphrase=None, key=None, trust=2, source="agent", meaning_weight=None)` | Opens the store at `path`, made if missing with `embedding`'s dimensions; as a guest if another program has it. `passphrase` or `key` for an encrypted store. `trust` and `source` say what the documents are, for Silt's trust rules (by default an agent's notes). `meaning_weight` 0 to 1 weighs meaning against exact words (by default the store's setting) |
| `SiltVectorStore.from_texts(texts, embedding, metadatas=None, *, ids=None, path=...)` | Opens the store at `path` and adds the texts |
| `add_texts(texts, metadatas=None, *, ids=None)`, `add_documents(documents, ids=None)` | Adds documents and returns their ids. An id you give that is already there replaces that document; without ids, new ones are made |
| `similarity_search(query, k=4)`, `similarity_search_with_score(query, k=4)` | The `k` best documents by meaning and exact words; scores run from 0 to 1 |
| `similarity_search_by_vector(embedding, k=4)` | By meaning only |
| `get_by_ids(ids)`, `delete(ids)` | Documents by id; deleting hides them at once, and the store's next sleep removes them from every file |
| `as_retriever(...)` | LangChain's retriever, from `VectorStore` |
| `close()` | Closes the store |

- Each document is one Silt memory. Its id is kept as an entity on the memory (`lc:` and the id in hex), and its metadata in the memory's provenance as JSON, so both come back exactly.
- What Silt does underneath still applies: memories fade (with a helper model), trust rules hold, recall mixes meaning and exact words, and `store.store` is the `silt_memory.Store` for everything else (sleep, snapshot, the brief).

## LlamaIndex: `llama-index-vector-stores-silt`

A LlamaIndex vector store, so a `VectorStoreIndex`, its retrievers and query engines can keep their nodes in a Silt store.

```bash
pip install ./crates/silt-py ./adapters/llama-index-vector-stores-silt
```

```python
from llama_index.core import Document, StorageContext, VectorStoreIndex
from llama_index.vector_stores.silt import SiltVectorStore

store = SiltVectorStore.open("/tmp/li-store", 384, trust=3, source="user")   # 384: your embedding model's dimensions
index = VectorStoreIndex.from_documents([Document(text="The office is in Porto.", doc_id="office")], storage_context=StorageContext.from_defaults(vector_store=store), embed_model=my_embed_model)
nodes = index.as_retriever(similarity_top_k=3).retrieve("where is the office?")
store.close()
```

| Call | What it does |
| --- | --- |
| `SiltVectorStore.open(path, dims, *, model_id="llama-index", passphrase=None, key=None, trust=2, source="agent")` | Opens the store at `path`, made if missing for embeddings of `dims` numbers; as a guest if another program has it. `passphrase` or `key` for an encrypted store; `trust` and `source` say what the nodes are |
| `add(nodes)` | Adds embedded nodes (LlamaIndex embeds them first). A node id that is already there is replaced |
| `query(VectorStoreQuery)` | The `similarity_top_k` best nodes by meaning, and exact words when there is a query string. Metadata filters with `==` and `!=` (and, or, not) and `doc_ids` and `node_ids` narrow it; other operators raise `NotImplementedError` |
| `delete(ref_doc_id)` | Deletes every node of that source document |
| `get_nodes(node_ids, filters=None)`, `delete_nodes(node_ids, filters=None)` | Nodes by id |
| `client` | The `silt_memory.Store`, for everything else |
| `close()` | Closes the store |

Each node is one Silt memory, its node id and source document id kept as entities, and the node itself (metadata, relationships) as LlamaIndex's own node dict in the provenance.

## Testing an adapter

```bash
uv pip install --python bench/.venv/bin/python -e "adapters/langchain-silt[test]"
bench/.venv/bin/python -m pytest -q adapters/langchain-silt/tests
uv pip install --python bench/.venv/bin/python -e "adapters/llama-index-vector-stores-silt[test]"
bench/.venv/bin/python -m pytest -q adapters/llama-index-vector-stores-silt/tests
```
