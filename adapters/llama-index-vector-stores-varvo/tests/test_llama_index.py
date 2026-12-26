"""Varvo behind LlamaIndex: an index built over it, queried, filtered, deleted by document, reopened."""
import hashlib
import tempfile

import pytest
from llama_index.core import Document, StorageContext, VectorStoreIndex
from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.core.vector_stores.types import ExactMatchFilter, FilterOperator, MetadataFilter, MetadataFilters, VectorStoreQuery

from llama_index.vector_stores.varvo import VarvoVectorStore

DIMS = 16


class HashEmbedding(BaseEmbedding):
    """Deterministic and different per text: enough for tests, meaningless otherwise."""

    def _vec(self, text: str):
        h = hashlib.sha256(text.encode()).digest()
        return [b / 255 - 0.5 for b in h[:DIMS]]

    def _get_text_embedding(self, text):
        return self._vec(text)

    def _get_query_embedding(self, query):
        return self._vec(query)

    async def _aget_query_embedding(self, query):
        return self._vec(query)


def build(path, **kwargs):
    store = VarvoVectorStore.open(path, DIMS, **kwargs)
    docs = [Document(text="The user prefers green tea.", doc_id="d-tea", metadata={"topic": "drink"}), Document(text="The office is in Porto.", doc_id="d-office", metadata={"topic": "place"})]
    index = VectorStoreIndex.from_documents(docs, storage_context=StorageContext.from_defaults(vector_store=store), embed_model=HashEmbedding())
    return store, index


def test_an_index_over_varvo_answers_filters_deletes_and_survives_a_reopen():
    path = tempfile.mkdtemp() + "/s"
    store, index = build(path, passphrase="li phrase")
    got = index.as_retriever(similarity_top_k=1).retrieve("The user prefers green tea.")
    assert got[0].node.get_content() == "The user prefers green tea." and got[0].node.metadata == {"topic": "drink"}
    assert got[0].node.ref_doc_id == "d-tea"
    q = VectorStoreQuery(query_embedding=HashEmbedding()._vec("anything"), similarity_top_k=2, filters=MetadataFilters(filters=[ExactMatchFilter(key="topic", value="place")]))
    r = store.query(q)
    assert [n.get_content() for n in r.nodes] == ["The office is in Porto."]
    with pytest.raises(NotImplementedError):
        store.query(VectorStoreQuery(query_embedding=q.query_embedding, similarity_top_k=2, filters=MetadataFilters(filters=[MetadataFilter(key="topic", value="a", operator=FilterOperator.GT)])))
    node_id = got[0].node.node_id
    assert [n.node_id for n in store.get_nodes([node_id])] == [node_id]
    store.delete("d-tea")
    assert store.get_nodes([node_id]) == []
    store.close()

    again = VarvoVectorStore.open(path, DIMS, passphrase="li phrase")
    index = VectorStoreIndex.from_vector_store(again, embed_model=HashEmbedding())
    left = index.as_retriever(similarity_top_k=5).retrieve("Porto")
    assert [n.node.get_content() for n in left] == ["The office is in Porto."], "the deleted document stays deleted"
    again.close()


def test_adding_a_node_again_replaces_it():
    store, index = build(tempfile.mkdtemp() + "/s")
    node = store.get_nodes([index.as_retriever(similarity_top_k=1).retrieve("The office is in Porto.")[0].node.node_id])[0]
    node.text = "The office moved to Lisbon."
    node.embedding = HashEmbedding()._vec(node.text)
    store.add([node])
    assert [n.get_content() for n in store.get_nodes([node.node_id])] == ["The office moved to Lisbon."]
    store.close()


def test_replacing_keeps_trust_and_similarities_are_cosines():
    path = tempfile.mkdtemp() + "/s"
    store, index = build(path)
    hit = index.as_retriever(similarity_top_k=1).retrieve("The office is in Porto.")[0]
    assert hit.node.get_content() == "The office is in Porto." and -1.0 <= hit.score <= 1.0 + 1e-6 and abs(hit.score) > 0.05  # a cosine, not a rank fusion score (about 0.01)
    node = store.get_nodes([hit.node.node_id])[0]
    store.close()
    low = VarvoVectorStore.open(path, DIMS, trust=0, source="web")
    node.text, node.embedding = "Moved, says a web page.", HashEmbedding()._vec("Moved, says a web page.")
    with pytest.raises(ValueError, match="Trust"):
        low.add([node])
    assert [n.get_content() for n in low.get_nodes([node.node_id])] == ["The office is in Porto."]
    with pytest.raises(ValueError):
        low.add([node, node])
    low.close()
