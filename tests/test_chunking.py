from trident import chunking as ck
from trident.textutil import est_tokens, lex_tokens

PROSE = "\n\n".join(f"Sentence number {i} talks about topic {i}. It has a second sentence for length." for i in range(80))


def test_prose_respects_budget_and_has_no_empty_chunks():
    chunks = ck.chunk_prose([(None, PROSE)], "Doc", max_tok=120, overlap=20, min_tok=30)
    assert len(chunks) > 3
    assert all(c.text.strip() for c in chunks)
    assert max(est_tokens(c.text) for c in chunks) <= 120 * 1.3


def test_prose_overlap_repeats_content():
    chunks = ck.chunk_prose([(None, PROSE)], "Doc", max_tok=120, overlap=30, min_tok=30)
    shared = set(chunks[0].text.split("\n\n")) & set(chunks[1].text.split("\n\n"))
    assert shared, "consecutive chunks should share an overlapping paragraph"


def test_headings_become_context_and_do_not_straddle():
    text = "# Alpha\n\n" + ("alpha body text. " * 40) + "\n\n# Beta\n\n" + ("beta body text. " * 40)
    chunks = ck.chunk_prose([(None, text)], "Guide", max_tok=100, overlap=0, min_tok=20)
    assert any(c.ctx == "Guide > Alpha" for c in chunks)
    assert any(c.ctx == "Guide > Beta" for c in chunks)
    for c in chunks:
        assert not ("alpha body" in c.text and "beta body" in c.text)


def test_page_metadata_is_tracked():
    chunks = ck.chunk_prose([(1, "First page text. " * 30), (2, "Second page text. " * 30)], "P", max_tok=400, overlap=0, min_tok=10)
    assert chunks[0].meta["page_start"] == 1
    assert chunks[-1].meta["page_end"] == 2


def test_giant_sentence_and_cjk_do_not_hang():
    chunks = ck.chunk_prose([(None, "word " * 5000)], "X", max_tok=100, overlap=10, min_tok=10)
    assert len(chunks) > 10
    cjk = ck.chunk_prose([(None, "这是一个很长的句子" * 400)], "X", max_tok=100, overlap=0, min_tok=10)
    assert len(cjk) > 2


def test_python_code_splits_on_symbols_with_line_numbers():
    src = "import os\n\n\ndef a():\n    return 1\n\n\nclass B:\n    def m(self):\n        return 2\n"
    chunks = ck.chunk_code(src, "x.py", max_tok=200)
    names = [c.meta["section"] for c in chunks]
    assert "a" in names and "B" in names
    b = next(c for c in chunks if c.meta["section"] == "B")
    assert b.meta["line_start"] == 8 and "def m" in b.text


def test_transcript_windows_are_ordered_and_timestamped():
    segs = [{"start": i * 10.0, "end": i * 10.0 + 9.0, "text": f"spoken line {i} " * 5} for i in range(40)]
    chunks = ck.chunk_transcript(segs, "Talk", max_tok=80, max_seconds=60)
    starts = [c.meta["ts_start"] for c in chunks]
    assert starts == sorted(starts) and len(chunks) > 3
    assert all(c.meta["ts_end"] > c.meta["ts_start"] for c in chunks)
    assert "[00:00-" in chunks[0].ctx


def test_csv_repeats_header_in_every_chunk():
    rows = "id,name\n" + "\n".join(f"{i},name{i}" for i in range(300))
    chunks = ck.chunk_csv(rows, "t", max_tok=100)
    assert len(chunks) > 3 and all(c.text.startswith("id | name") for c in chunks)


def test_log_keeps_stack_trace_with_its_entry():
    log = "2026-01-01 00:00:00 ERROR boom\nTraceback (most recent call last):\n  File x\nValueError: bad\n2026-01-01 00:00:01 INFO ok\n"
    chunks = ck.chunk_log(log, "app.log", max_tok=1000)
    assert "Traceback" in chunks[0].text and "ValueError" in chunks[0].text


def test_lex_tokens_split_cjk_per_character():
    assert lex_tokens("你好 world") == ["你", "好", "world"]
