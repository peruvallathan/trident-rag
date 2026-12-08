import time
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

import trident.engine as E  # noqa: E402
from trident.config import Settings  # noqa: E402
from trident.llm import HashEmbedder, StubLLM  # noqa: E402

APP = str(Path(__file__).resolve().parent.parent / "app.py")


@pytest.fixture()
def data_dir(tmp_path, monkeypatch):
    import streamlit as st

    st.cache_resource.clear()  # the app caches its Engine per process; every test needs a fresh one
    st.cache_data.clear()
    monkeypatch.setenv("TRIDENT_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("TRIDENT_WEB", "false")
    orig = E.Engine.__init__
    monkeypatch.setattr(E.Engine, "__init__", lambda self, cfg=None, **kw: orig(self, cfg, llm=StubLLM(), embedder=HashEmbedder(), **kw))
    return tmp_path


def test_ui_renders_and_answers(data_dir):
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    at.chat_input[0].set_value("hello there").run()
    assert not at.exception
    assert [m.name for m in at.chat_message] == ["user", "assistant"]


def test_newest_exchange_is_listed_first_under_the_input(data_dir):
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.chat_input[0].set_value("first question").run()
    at.chat_input[0].set_value("second question").run()
    texts = [m.markdown[0].value for m in at.chat_message if m.name == "user"]
    assert texts == ["second question", "first question"]


def test_new_document_becomes_active_and_older_ones_go_to_history(data_dir):
    seed = E.Engine(Settings(data_dir=data_dir, web_enabled=False))
    seed.ingest_bytes("old.txt", b"The old handbook says lunch is at noon every day. " * 10)
    time.sleep(0.02)
    seed.ingest_bytes("new.txt", b"The new handbook says lunch is at one o'clock every day. " * 10)
    seed.store.close()
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    assert any("Document history (1)" in e.label for e in at.sidebar.expander)
    at.chat_input[0].set_value("When is lunch according to the handbook?").run()
    docs = {s["doc"] for s in at.session_state["exchanges"][-1]["meta"]["sources"]}
    assert docs == {"new.txt"}, "history documents must not leak into answers"


def test_chat_moves_to_history_under_its_document_name(data_dir):
    seed = E.Engine(Settings(data_dir=data_dir, web_enabled=False))
    seed.ingest_bytes("handbook.txt", b"The handbook says lunch is at noon every day. " * 10)
    seed.store.close()
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.chat_input[0].set_value("When is lunch?").run()
    assert [m.name for m in at.chat_message] == ["user", "assistant"]

    time.sleep(0.02)  # a newer document is indexed: handbook.txt and its chat go to history
    other = E.Engine(Settings(data_dir=data_dir, web_enabled=False))
    other.ingest_bytes("menu.txt", b"The cafeteria menu lists soup and bread on Fridays. " * 10)
    other.store.close()
    at.run()
    assert not at.exception
    assert [m.name for m in at.chat_message] == [], "the window starts fresh for the new document"
    assert any("Chat history (1)" in e.label for e in at.sidebar.expander)
    assert any("handbook.txt" in c.value for e in at.sidebar.expander for c in e.markdown)
