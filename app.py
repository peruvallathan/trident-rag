"""Trident RAG: Streamlit UI.   streamlit run app.py"""
from __future__ import annotations

import html
import json

import streamlit as st

from trident.chatlog import SEP, label_of, scope_of
from trident.engine import Engine
from trident.parsers import IngestError

st.set_page_config(page_title="Trident RAG", page_icon="🔱", layout="wide", initial_sidebar_state="expanded")

st.markdown(
    """
<style>
  .block-container {padding-top: 1.6rem; max-width: 1100px;}
  div[data-testid="stFormSubmitButton"] > button {
      width: 100%; min-height: 3rem; font-size: 1.02rem; font-weight: 600; border-radius: 10px;}
  /* compact, readable action buttons in the document and chat lists */
  [class*="st-key-act_"] button {min-height: 2.2rem; padding: 0.15rem 0.5rem; font-size: 0.85rem; font-weight: 500; border-radius: 8px; width: 100%;}
  [data-testid="stFileUploaderDropzone"] {padding: 1.4rem; border-radius: 12px;}
  .trident-title {font-size: 2.1rem; font-weight: 800; letter-spacing: -0.02em; margin: 0;}
  .trident-sub {color: #5b6472; margin: 0 0 1rem 0;}
  .doc-meta {color: #5b6472; font-size: 0.8rem;}
</style>
""",
    unsafe_allow_html=True,
)

ROUTE_LABEL = {"docs": "📄 Your documents", "web": "🌐 Web search", "general": "🧠 General knowledge"}
KIND_EMOJI = {"pdf": "📕", "docx": "📘", "image": "🖼️", "audio": "🎧", "video": "🎬", "code": "💻", "csv": "📊", "json": "🧩", "log": "🧾", "web": "🌐", "html": "🌐", "markdown": "📝", "text": "📄"}
FILE_TYPES = ["pdf", "docx", "txt", "md", "html", "csv", "json", "py", "js", "ts", "java", "go", "rs", "log", "png", "jpg", "jpeg", "mp3", "wav", "m4a", "mp4", "mov", "mkv", "webm"]


@st.cache_resource(show_spinner="Starting Trident…")
def get_engine() -> Engine:
    return Engine()


@st.cache_data(ttl=10, show_spinner=False)
def health_snapshot(_nonce: int) -> dict:
    return get_engine().health()


engine = get_engine()
ss = st.session_state
ss.setdefault("nonce", 0)
ss.setdefault("scope", None)  # which document set the visible conversation belongs to
ss.setdefault("exchanges", [])  # [{"question", "answer", "meta"}] for that scope
ss.setdefault("view_scope", None)  # read-only archived chat being viewed


def refresh() -> None:
    ss.nonce += 1


def doc_line(d) -> str:
    return f"{KIND_EMOJI.get(d.kind, '📄')} **{html.escape(d.name[:30])}**  \n<span class='doc-meta'>{d.kind} · {d.n_chunks} chunks</span>"


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.markdown("### 🔱 Trident RAG")
    h = health_snapshot(ss.nonce)
    if not h["ollama"]:
        st.error("Ollama is not reachable. Start it with `ollama serve`.")
    else:
        if not h["llm_ready"]:
            st.warning(f"Model missing: `ollama pull {engine.llm.name}`")
        if not h["embedder_ready"]:
            st.warning(f"Embedding model missing: `ollama pull {engine.embedder.name}`")
        if h["llm_ready"] and h["embedder_ready"]:
            st.success(f"Local models ready · {engine.llm.name}")

    if h["needs_reindex"]:
        st.warning("The embedding model changed. Re-embed your documents to continue.")
        if st.button("Re-embed all documents", type="primary", icon=":material/sync:"):
            bar = st.progress(0.0, text="Re-embedding")
            engine.reindex(lambda stage, f: bar.progress(min(f, 1.0), text=stage))
            refresh()
            st.rerun()

    st.markdown("#### Add knowledge")
    with st.form("ingest", clear_on_submit=True):
        files = st.file_uploader("Files", accept_multiple_files=True, type=FILE_TYPES, label_visibility="collapsed")
        url = st.text_input("Web page or video URL", placeholder="https://…  (click Index, no Enter needed)")
        go = st.form_submit_button("➕  Index", type="primary")

    newly_indexed: list[int] = []
    if go:
        jobs = [(f.name, f.getvalue()) for f in files or []]
        if not jobs and not url.strip():
            st.info("Choose a file or paste a URL first.")
        for name, data in jobs + ([(url.strip(), None)] if url.strip() else []):
            with st.status(f"Indexing {name[:48]}", expanded=True) as status:
                bar = st.progress(0.0)
                try:
                    cb = lambda stage, f: bar.progress(min(f, 1.0), text=stage)  # noqa: E731
                    r = engine.ingest_bytes(name, data, cb) if data is not None else engine.ingest_url(name, cb)
                    newly_indexed.append(r.doc_id)
                    msg = {"added": "indexed", "replaced": "updated (old version removed)", "duplicate": "already indexed"}[r.status]
                    status.update(label=f"{r.name[:48]}: {msg} · {r.chunks} chunks", state="complete", expanded=False)
                except IngestError as e:
                    status.update(label=f"{name[:48]}: failed", state="error", expanded=True)
                    st.error(str(e))
                except Exception as e:  # keep the UI alive on unexpected parser/model errors
                    status.update(label=f"{name[:48]}: failed", state="error", expanded=True)
                    st.error(f"{type(e).__name__}: {e}")
        refresh()

    # ---- active documents / history -------------------------------------------
    docs = engine.documents()
    all_ids = {d.id for d in docs}
    raw = engine.store.get_meta("ui_active_ids")
    if raw is None:  # first run: only the newest document is active
        active = {docs[0].id} if docs else set()
    else:
        active = set(json.loads(raw)) & all_ids

    def set_active(ids: set[int]) -> None:
        engine.store.set_meta("ui_active_ids", json.dumps(sorted(ids)))
        ss.view_scope = None

    if newly_indexed:  # a new document becomes the active one; earlier documents (and their chats) move to history
        active = {i for i in newly_indexed if i in all_ids}
        set_active(active)

    st.markdown("#### Active documents")
    if not active:
        st.caption("No active document. Answers come from the web or general knowledge.")
    for d in docs:
        if d.id not in active:
            continue
        st.markdown(doc_line(d), unsafe_allow_html=True)
        b1, b2 = st.columns(2)
        if b1.button("History", icon=":material/inventory_2:", key=f"act_hist_{d.id}", help="Stop using this document; it moves to History"):
            set_active(active - {d.id})
            refresh()
            st.rerun()
        if b2.button("Delete", icon=":material/delete:", key=f"act_del_{d.id}", help="Delete this document permanently"):
            engine.remove(d.id)
            set_active(active - {d.id})
            refresh()
            st.rerun()
    scope_ids: list[int] = sorted(active)

    older = [d for d in docs if d.id not in active]
    if older:
        with st.expander(f"🗂️ Document history ({len(older)})"):
            st.caption("Not used in answers. Restore one to use it again.")
            for d in older:
                st.markdown(doc_line(d), unsafe_allow_html=True)
                b1, b2 = st.columns(2)
                if b1.button("Restore", icon=":material/undo:", key=f"act_restore_{d.id}", help="Use this document again"):
                    set_active(active | {d.id})
                    refresh()
                    st.rerun()
                if b2.button("Delete", icon=":material/delete:", key=f"act_delh_{d.id}", help="Delete this document permanently"):
                    engine.remove(d.id)
                    refresh()
                    st.rerun()

    # ---- chat scope: the conversation belongs to the documents that are active ----
    scope_key = scope_of([d.name for d in docs if d.id in active])
    if ss.scope != scope_key:
        ss.scope = scope_key
        ss.exchanges = engine.chats.load(scope_key)

    groups = engine.chats.groups(exclude=scope_key)
    if groups:
        with st.expander(f"💬 Chat history ({len(groups)})"):
            st.caption("Conversations are filed under the document they were about.")
            for g in groups:
                st.markdown(f"**{html.escape(g.label[:60])}**  \n<span class='doc-meta'>{g.count} question{'s' if g.count != 1 else ''}</span>", unsafe_allow_html=True)
                for q in g.questions[:3]:
                    st.caption("• " + q[:70])
                b1, b2 = st.columns(2)
                gk = abs(hash(g.scope)) % 10**9
                if b1.button("Open", icon=":material/chat:", key=f"act_open_{gk}", help="Reopen this conversation"):
                    names = [n for n in g.scope.split(SEP) if n]
                    ids = {d.id for d in docs if d.name in names}
                    if len(ids) == len(names):  # all its documents still exist: restore them and continue the chat
                        set_active(ids)
                    else:  # a document was deleted: show the chat read-only
                        ss.view_scope = g.scope
                    refresh()
                    st.rerun()
                if b2.button("Delete", icon=":material/delete:", key=f"act_delchat_{gk}", help="Delete this conversation"):
                    engine.chats.delete(g.scope)
                    st.rerun()

    with st.expander("⚙️ Settings"):
        web_on = st.toggle("Allow web search", value=engine.cfg.web_enabled)
        inspect = st.toggle("Show retrieval details", value=False)
        if st.button("Clear current chat", icon=":material/chat_bubble:"):
            engine.chats.delete(scope_key)
            ss.exchanges = []
            st.rerun()
        if st.button("Remove ALL documents and chats", icon=":material/delete_forever:"):
            engine.clear()
            engine.chats.clear()
            ss.exchanges = []
            ss.view_scope = None
            refresh()
            st.rerun()
    st.caption(f"{h['documents']} docs · {h['chunks']} chunks · {h['queries']} queries · cache hit rate {h['cache_hit_rate']:.0%}")


# ------------------------------------------------------------------ chat
st.markdown('<p class="trident-title">🔱 Trident RAG</p><p class="trident-sub">Hybrid · Agentic · Multimodal · fully local</p>', unsafe_allow_html=True)


def render_meta(meta: dict) -> None:
    bits = [ROUTE_LABEL.get(meta.get("route", ""), meta.get("route", ""))]
    if meta.get("from_cache"):
        bits.append("⚡ cached")
    if meta.get("latency_ms") is not None:
        bits.append(f"{meta['latency_ms'] / 1000:.1f}s")
    if meta.get("reason"):
        bits.append(meta["reason"])
    st.caption(" · ".join(bits))
    sources = meta.get("sources") or []
    if sources:
        ordered = sorted(sources, key=lambda s: (not s.get("cited"), s["n"]))
        with st.expander(f"Sources ({sum(1 for s in sources if s.get('cited'))} cited of {len(sources)})"):
            for s in ordered:
                mark = "✅" if s.get("cited") else "▫️"
                st.markdown(f"{mark} **[{s['n']}] {s['label']}**" + (f"  ·  [open]({s['url']})" if s.get("url") else ""))
                st.markdown("> " + s["text"][:420].replace("\n", " ") + ("…" if len(s["text"]) > 420 else ""))
                if meta.get("inspect") and s.get("score") is not None:
                    st.caption(f"fused={s['score']} · dense={s.get('dense')} · bm25={s.get('lexical')}{' · neighbour' if s.get('expanded') else ''}")
    if meta.get("inspect"):
        with st.expander("Retrieval details"):
            st.code(json.dumps({"standalone_question": meta.get("standalone_question"), "support": meta.get("support"), "trace": meta.get("trace")}, indent=2, ensure_ascii=False), language="json")


viewing = ss.view_scope is not None
shown = engine.chats.load(ss.view_scope) if viewing else ss.exchanges

input_box = st.container()  # the chat box sits at the top of the window
live = st.container()  # the exchange in progress appears directly under it
past = st.container()  # earlier exchanges below, newest first

with input_box:
    if viewing:
        st.info(f"Viewing an archived chat about **{label_of(ss.view_scope)}**. Its documents are no longer indexed, so it is read-only.")
        if st.button("Back to current chat", icon=":material/arrow_back:", key="act_back"):
            ss.view_scope = None
            st.rerun()
    else:
        names = label_of(scope_key)
        st.caption(f"Chatting about: **{names}**")
    prompt = st.chat_input("Ask about your documents, the web, or anything else…", disabled=viewing)

with past:
    for ex in reversed(shown):
        with st.chat_message("user"):
            st.markdown(ex["question"])
        with st.chat_message("assistant"):
            st.markdown(ex["answer"])
            if ex.get("meta"):
                render_meta(ex["meta"])

if prompt and not viewing:
    history = [m for ex in ss.exchanges for m in ({"role": "user", "content": ex["question"]}, {"role": "assistant", "content": ex["answer"]})]
    with live:
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            route_ph, text_ph = st.empty(), st.empty()
            buf, final, failed = "", None, None
            text_ph.markdown("_Thinking…_")
            for ev in engine.ask(prompt, history=history, doc_ids=scope_ids if docs else None, web=web_on):
                if ev["type"] == "route":
                    route_ph.caption(f"{ROUTE_LABEL.get(ev['route'], ev['route'])} · {ev['reason']}")
                elif ev["type"] == "token":
                    buf += ev["text"]
                    text_ph.markdown(buf + "▌")
                elif ev["type"] == "done":
                    final = ev
                elif ev["type"] == "error":
                    failed = ev["message"]
                    text_ph.error(failed)
                    break
            if final:
                text_ph.markdown(final["answer"])
                route_ph.empty()
                meta = {k: final.get(k) for k in ("route", "reason", "sources", "from_cache", "latency_ms", "support", "standalone_question", "trace")}
                render_meta({**meta, "inspect": inspect})
                engine.chats.add(scope_key, prompt, final["answer"], meta)  # saved under the active document(s)
                ss.exchanges.append({"question": prompt, "answer": final["answer"], "meta": meta})
                refresh()
