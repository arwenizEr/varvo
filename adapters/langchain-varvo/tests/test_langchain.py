"""What Varvo adds: an encrypted store, persistence across opens, trust, and a retriever."""
import tempfile

from langchain_core.embeddings import DeterministicFakeEmbedding

from langchain_varvo import VarvoVectorStore


def test_documents_survive_a_reopen_in_an_encrypted_store():
    path, emb = tempfile.mkdtemp() + "/s", DeterministicFakeEmbedding(size=8)
    vs = VarvoVectorStore.open(path, emb, passphrase="lc phrase", trust=3, source="user")
    vs.add_texts(["the user likes green tea", "the office is in Porto"], [{"topic": "drink"}, {"topic": "place"}], ids=["tea", "office"])
    vs.close()
    vs = VarvoVectorStore.open(path, emb, passphrase="lc phrase")
    docs = vs.as_retriever(search_kwargs={"k": 1}).invoke("the user likes green tea")
    assert docs[0].id == "tea" and docs[0].metadata == {"topic": "drink"}
    hits = vs.store.search("tea", emb.embed_query("the user likes green tea"), k=1)
    assert hits[0]["trust"] == 3 and hits[0]["source"] == "user"
    vs.close()
