import numpy as np

from trident.chunking import Chunk
from trident.llm import HashEmbedder
from trident.store import Store, chunk_hash, fts_query


def _add(st, emb, name, sha, texts):
    chunks = [Chunk(t, ctx=name) for t in texts]
    hs = [chunk_hash(emb.name, c.index_text) for c in chunks]
    return st.add_document(name, "text", sha, "", chunks, hs, emb.embed_documents([c.index_text for c in chunks]))


def test_add_search_delete_roundtrip():
    st, emb = Store(":memory:"), HashEmbedder()
    a = _add(st, emb, "a.txt", "1", ["the quick brown fox", "lazy dogs sleep"])
    b = _add(st, emb, "b.txt", "2", ["quantum chromodynamics lecture"])
    assert st.stats() == {"documents": 2, "chunks": 3}
    lex = st.fts_search("quantum", 5)
    assert lex and st.get_chunks([lex[0][0]])[lex[0][0]].doc_name == "b.txt"
    dense = st.dense_search(emb.embed_query("brown fox"), 3)
    assert st.get_chunks([dense[0][0]])[dense[0][0]].doc_name == "a.txt"
    assert st.delete_document(b)
    assert st.fts_search("quantum", 5) == []
    assert st.stats()["documents"] == 1 and a


def test_scope_filter_applies_to_both_retrievers():
    st, emb = Store(":memory:"), HashEmbedder()
    a = _add(st, emb, "a", "1", ["shared keyword alpha"])
    b = _add(st, emb, "b", "2", ["shared keyword beta"])
    assert {st.get_chunks([i])[i].doc_id for i, _ in st.fts_search("shared keyword", 5, [a])} == {a}
    assert {st.get_chunks([i])[i].doc_id for i, _ in st.dense_search(emb.embed_query("shared keyword"), 5, [b])} == {b}
    assert st.fts_search("shared", 5, []) == []


def test_fingerprint_tracks_content_not_time():
    st, emb = Store(":memory:"), HashEmbedder()
    f0 = st.fingerprint()
    a = _add(st, emb, "a", "sha-a", ["text"])
    f1 = st.fingerprint()
    assert f0 != f1 and f1 == st.fingerprint()
    st.delete_document(a)
    assert st.fingerprint() == f0


def test_embedding_reuse_by_hash():
    st, emb = Store(":memory:"), HashEmbedder()
    _add(st, emb, "a", "1", ["reuse me"])
    h = chunk_hash(emb.name, "a\nreuse me")
    assert h in st.reusable_embeddings([h])


def test_fts_query_is_injection_safe():
    q = fts_query('what" OR NEAR(a b) AND * is "this"')
    assert q and "NEAR(" not in q.replace('"near"', "")


def test_dimension_mismatch_is_loud():
    st, emb = Store(":memory:"), HashEmbedder(64)
    _add(st, emb, "a", "1", ["x y z"])
    try:
        st.dense_search(np.ones(128, np.float32), 3)
    except ValueError as e:
        assert "dimension" in str(e)
    else:
        raise AssertionError("expected ValueError")
