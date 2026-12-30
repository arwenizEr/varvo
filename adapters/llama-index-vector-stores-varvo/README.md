# llama-index-vector-stores-varvo

[Varvo](https://pypi.org/project/varvo/) is a disk-native memory system for AI agents: one store on an ordinary filesystem, with recall by meaning and exact words, fading, trust rules and sessions.

A LlamaIndex vector store, so a `VectorStoreIndex`, its retrievers and query engines can keep their nodes in a Varvo store.

```bash
pip install llama-index-vector-stores-varvo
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

## Chat store: `VarvoChatStore`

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
| `set_messages`, `get_messages`, `add_message`, `delete_messages`, `delete_message`, `delete_last_message`, `get_keys` | LlamaIndex's interface, by key. `set_messages` embeds the whole conversation in one batch and makes it durable with one flush (50 messages: 144 ms instead of 733 one by one) |
| `client`, `close()` | The `varvo.Store`; closing it |

License: Apache-2.0.
