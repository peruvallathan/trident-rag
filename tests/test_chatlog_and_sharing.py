import numpy as np

from trident.chatlog import ChatLog, label_of, scope_of
from trident.chunking import Chunk
from trident.llm import HashEmbedder
from trident.store import Store, chunk_hash


def test_chats_are_grouped_by_document_set():
    log = ChatLog(":memory:")
    a, b = scope_of(["b.pdf", "a.pdf"]), scope_of(["c.txt"])
    assert a == scope_of(["a.pdf", "b.pdf"])  # order independent
    log.add(a, "q1", "a1", {"route": "docs"})
    log.add(a, "q2", "a2")
    log.add(b, "q3", "a3")
    assert [x["question"] for x in log.load(a)] == ["q1", "q2"] and log.load(a)[0]["meta"]["route"] == "docs"
    groups = log.groups(exclude=b)
    assert len(groups) == 1 and groups[0].label == "a.pdf, b.pdf" and groups[0].count == 2 and groups[0].questions == ["q2", "q1"]
    log.delete(a)
    assert log.load(a) == [] and label_of("") .startswith("No document")


def test_second_process_sees_documents_added_by_the_first(tmp_path):
    """The API and the UI share one SQLite file; the UI must see API uploads without a restart."""
    emb = HashEmbedder()
    ui, api = Store(tmp_path / "t.db"), Store(tmp_path / "t.db")
    q = emb.embed_query("tomato soil acidity")
    assert ui.dense_search(q, 3) == []
    c = [Chunk("tomato soil acidity notes", ctx="g")]
    api.add_document("g.txt", "text", "sha", "", c, [chunk_hash(emb.name, c[0].index_text)], emb.embed_documents([c[0].index_text]))
    assert ui.dense_search(q, 3) and ui.stats()["chunks"] == 1
    assert isinstance(ui.vectors([ui.dense_search(q, 1)[0][0]]), np.ndarray)
