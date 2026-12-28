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


def test_replacing_keeps_trust_and_the_old_document_until_the_new_is_written():
    import pytest
    path, emb = tempfile.mkdtemp() + "/s", DeterministicFakeEmbedding(size=8)
    vs = VarvoVectorStore.open(path, emb, trust=3, source="user")
    vs.add_texts(["user fact"], ids=["f"])
    vs.close()
    web = VarvoVectorStore.open(path, emb, trust=0, source="web")
    with pytest.raises(ValueError, match="Trust"):
        web.add_texts(["web says otherwise"], ids=["f"])
    assert [d.page_content for d in web.get_by_ids(["f"])] == ["user fact"]
    with pytest.raises(ValueError):
        web.add_texts(["a", "b"], ids=["x", "x"])
    web.close()


def test_scores_are_similarities_and_filters_apply():
    path, emb = tempfile.mkdtemp() + "/s", DeterministicFakeEmbedding(size=8)
    vs = VarvoVectorStore.open(path, emb)
    vs.add_texts(["apple pie", "apple tart", "pear"], [{"k": "a"}, {"k": "b"}, {}])
    (doc, score), = vs.similarity_search_with_score("apple pie", k=1)
    assert doc.page_content == "apple pie" and score > 0.99
    assert [d.page_content for d in vs.similarity_search("apple", k=3, filter={"k": "b"})] == ["apple tart"]
    assert vs.as_retriever(search_type="similarity_score_threshold", search_kwargs={"score_threshold": 0.5}).invoke("apple pie")[0].page_content == "apple pie"
    vs.close()


def test_a_guest_finds_replaces_and_deletes_its_own_documents_at_once():
    path, emb = tempfile.mkdtemp() + "/s", DeterministicFakeEmbedding(size=8)
    owner = VarvoVectorStore.open(path, emb)
    guest = VarvoVectorStore.open(path, emb)
    assert not guest.store.is_owner()
    guest.add_texts(["one"], ids=["x"])
    assert [d.page_content for d in guest.get_by_ids(["x"])] == ["one"]
    guest.add_texts(["two"], ids=["x"])
    assert [d.page_content for d in guest.get_by_ids(["x"])] == ["two"]
    guest.delete(["x"])
    assert guest.get_by_ids(["x"]) == []
    guest.close()
    owner.close()
