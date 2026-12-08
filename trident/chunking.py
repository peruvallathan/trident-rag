"""Structure-aware chunking.

One strategy per content type instead of a single splitter for everything:

* prose / markdown / pdf / docx / web : heading-aware, paragraph -> sentence -> word fallback,
                                        sentence-level overlap, small sections merged forward
* code                               : AST (python) or regex symbol boundaries, line numbers kept
* transcripts (audio / video)        : time windows built from ASR segments, with timestamps
* logs                               : entry blocks (stack traces stay attached to their entry)
* csv                                : row groups, header repeated in every chunk
* json / yaml                        : top-level item groups

Every chunk carries a short *context header* (document title > section) that is prepended
for embedding and BM25 only. It is never shown as answer text, but it disambiguates chunks
such as "Installation" that appear in many documents.
"""
from __future__ import annotations

import ast
import csv
import io
import json
import re
from dataclasses import dataclass, field

from .textutil import est_tokens, fmt_ts, normalize, split_sentences


@dataclass
class Chunk:
    text: str
    ctx: str = ""
    meta: dict = field(default_factory=dict)

    @property
    def index_text(self) -> str:
        return f"{self.ctx}\n{self.text}" if self.ctx else self.text


# --------------------------------------------------------------------------------------
# generic packing
# --------------------------------------------------------------------------------------
@dataclass
class _Unit:
    text: str
    section: str = ""
    meta: dict = field(default_factory=dict)
    heading: bool = False

    @property
    def tokens(self) -> int:
        return est_tokens(self.text)


def _hard_split(text: str, max_tok: int) -> list[str]:
    """Last resort for a single sentence longer than the budget: split on words."""
    words, out, cur = text.split(), [], []
    for w in words:
        cur.append(w)
        if est_tokens(" ".join(cur)) >= max_tok:
            out.append(" ".join(cur))
            cur = []
    if cur:
        out.append(" ".join(cur))
    if len(out) <= 1 and len(text) > max_tok * 6:  # no whitespace at all (CJK, minified text)
        step = max(1, int(max_tok * 0.9))
        return [text[i : i + step] for i in range(0, len(text), step)]
    return out


def _explode(unit: _Unit, max_tok: int) -> list[_Unit]:
    if unit.tokens <= max_tok:
        return [unit]
    pieces: list[str] = []
    for sent in split_sentences(unit.text):
        pieces.extend([sent] if est_tokens(sent) <= max_tok else _hard_split(sent, max_tok))
    return [_Unit(p, unit.section, dict(unit.meta)) for p in pieces]


def _merge_meta(units: list[_Unit]) -> dict:
    meta: dict = {}
    pages = [u.meta["page"] for u in units if "page" in u.meta]
    if pages:
        meta["page_start"], meta["page_end"] = min(pages), max(pages)
    lines_a = [u.meta["line_start"] for u in units if "line_start" in u.meta]
    lines_b = [u.meta["line_end"] for u in units if "line_end" in u.meta]
    if lines_a:
        meta["line_start"], meta["line_end"] = min(lines_a), max(lines_b)
    return meta


def _pack(units: list[_Unit], title: str, max_tok: int, overlap: int, min_tok: int) -> list[Chunk]:
    units = [e for u in units for e in _explode(u, max_tok)]
    chunks: list[Chunk] = []
    buf: list[_Unit] = []

    def flush(keep_overlap: bool = True) -> None:
        nonlocal buf
        body = [u for u in buf if not (u.heading and len(buf) == 1)]
        if not body:
            buf = []
            return
        text = "\n\n".join(u.text for u in buf).strip()
        sections = [u.section for u in buf if u.section]
        section = sections[0] if sections else ""
        ctx = f"{title} > {section}" if section and title else (section or title)
        meta = _merge_meta(buf)
        if section:
            meta["section"] = section
        chunks.append(Chunk(text=text, ctx=ctx, meta=meta))
        if keep_overlap and overlap > 0:
            tail, total = [], 0
            for u in reversed(buf):
                if u.heading or total + u.tokens > overlap:
                    break
                tail.insert(0, u)
                total += u.tokens
            buf = tail
        else:
            buf = []

    for u in units:
        cur = sum(x.tokens for x in buf)
        new_section = bool(buf) and u.section != buf[-1].section
        if buf and cur + u.tokens > max_tok:
            flush()
        elif new_section and cur >= min_tok:
            flush(keep_overlap=False)  # never straddle sections once the chunk is big enough
        buf.append(u)
    flush(keep_overlap=False)

    # a tiny trailing chunk is merged back into its predecessor when it fits
    if len(chunks) >= 2 and est_tokens(chunks[-1].text) < min_tok:
        last, prev = chunks[-1], chunks[-2]
        if est_tokens(prev.text) + est_tokens(last.text) <= int(max_tok * 1.25):
            prev.text += "\n\n" + last.text
            for k, v in last.meta.items():
                if k.endswith("_end") or k == "ts_end":
                    prev.meta[k] = v
            chunks.pop()
    return chunks


# --------------------------------------------------------------------------------------
# prose / markdown / pdf / docx / html
# --------------------------------------------------------------------------------------
_MD_HEAD = re.compile(r"^(#{1,6})\s+(.+?)\s*#*$")
_NUM_HEAD = re.compile(r"^(\d+(?:\.\d+){0,3})[.)]?\s+([A-ZÀ-ɏЀ-ӿ].{2,80})$")


def _heading(line: str) -> tuple[int, str] | None:
    s = line.strip()
    m = _MD_HEAD.match(s)
    if m:
        return len(m.group(1)), m.group(2).strip()
    m = _NUM_HEAD.match(s)
    if m and not s.endswith((".", ",", ";")):
        return m.group(1).count(".") + 1, s
    if 3 <= len(s) <= 70 and s.isupper() and not s.endswith((".", ",")) and any(c.isalpha() for c in s):
        return 1, s.title()
    return None


def chunk_prose(
    pages: list[tuple[int | None, str]],
    title: str,
    max_tok: int = 320,
    overlap: int = 48,
    min_tok: int = 60,
) -> list[Chunk]:
    """pages: [(page_number_or_None, text)]. Headings form a breadcrumb that follows the text."""
    units: list[_Unit] = []
    stack: list[tuple[int, str]] = []
    for page, text in pages:
        text = normalize(text)
        if not text:
            continue
        pmeta = {"page": page} if page is not None else {}
        for block in re.split(r"\n\s*\n", text):
            lines = [ln for ln in block.split("\n") if ln.strip()]
            if not lines:
                continue
            h = _heading(lines[0])
            head_line, rest = (lines[0], "\n".join(lines[1:])) if h else ("", "\n".join(lines))
            if h:
                level, name = h
                while stack and stack[-1][0] >= level:
                    stack.pop()
                stack.append((level, name))
                crumb = " > ".join(n for _, n in stack)
                units.append(_Unit(head_line.strip(), crumb, dict(pmeta), heading=True))
            if rest.strip():
                crumb = " > ".join(n for _, n in stack)
                units.append(_Unit(rest.strip(), crumb, dict(pmeta)))
    return _pack(units, title, max_tok, overlap, min_tok)


# --------------------------------------------------------------------------------------
# code
# --------------------------------------------------------------------------------------
_SYMBOL = re.compile(
    r"^\s*(?:export\s+)?(?:async\s+)?(?:public|private|protected|static|final|abstract|pub|fn|func|function|def|class|interface|struct|enum|impl|trait|type)\b[^\n]*"
)


def _code_segments(source: str, filename: str) -> list[tuple[str, int, int]]:
    lines = source.splitlines()
    segs: list[tuple[str, int, int]] = []
    if filename.endswith(".py"):
        try:
            tree = ast.parse(source)
            marks = []
            for node in tree.body:
                start = min([node.lineno] + [d.lineno for d in getattr(node, "decorator_list", [])])
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    marks.append((node.name, start, node.end_lineno))
            cursor = 1
            for name, a, b in marks:
                if a > cursor:
                    segs.append(("module", cursor, a - 1))
                segs.append((name, a, b))
                cursor = b + 1
            if cursor <= len(lines):
                segs.append(("module", cursor, len(lines)))
            return [s for s in segs if "\n".join(lines[s[1] - 1 : s[2]]).strip()]
        except SyntaxError:
            segs = []
    starts = [i + 1 for i, ln in enumerate(lines) if _SYMBOL.match(ln) and not ln.startswith((" ", "\t"))]
    if not starts:
        return [("file", 1, len(lines))] if lines else []
    if starts[0] > 1:
        starts.insert(0, 1)
    for idx, a in enumerate(starts):
        b = (starts[idx + 1] - 1) if idx + 1 < len(starts) else len(lines)
        head = lines[a - 1].strip()
        segs.append((head[:60] if a > 1 or _SYMBOL.match(lines[0]) else "module", a, b))
    return segs


def chunk_code(source: str, filename: str, max_tok: int = 320, overlap_lines: int = 3) -> list[Chunk]:
    lines = source.splitlines()
    chunks: list[Chunk] = []
    for name, a, b in _code_segments(source, filename):
        a0 = a
        while a0 <= b:
            end = a0
            tok = 0
            while end <= b and (tok + est_tokens(lines[end - 1]) <= max_tok or end == a0):
                tok += est_tokens(lines[end - 1])
                end += 1
            body = "\n".join(lines[a0 - 1 : end - 1])
            if body.strip():
                chunks.append(
                    Chunk(
                        text=body,
                        ctx=f"{filename} > {name}",
                        meta={"section": name, "line_start": a0, "line_end": end - 1},
                    )
                )
            if end > b:
                break
            a0 = max(a0 + 1, end - overlap_lines)
    return chunks


# --------------------------------------------------------------------------------------
# transcripts
# --------------------------------------------------------------------------------------
def chunk_transcript(
    segments: list[dict], title: str, max_tok: int = 320, max_seconds: float = 90.0, overlap_segments: int = 1
) -> list[Chunk]:
    """segments: [{'start': s, 'end': s, 'text': str}] from an ASR system."""
    segs = [s for s in segments if str(s.get("text", "")).strip()]
    chunks: list[Chunk] = []
    buf: list[dict] = []

    def flush() -> None:
        nonlocal buf
        if not buf:
            return
        a, b = float(buf[0]["start"]), float(buf[-1]["end"])
        text = " ".join(str(s["text"]).strip() for s in buf)
        chunks.append(
            Chunk(
                text=text,
                ctx=f"{title} [{fmt_ts(a)}-{fmt_ts(b)}]",
                meta={"ts_start": a, "ts_end": b, "section": f"{fmt_ts(a)}-{fmt_ts(b)}"},
            )
        )
        buf = buf[-overlap_segments:] if overlap_segments else []

    for s in segs:
        tok = sum(est_tokens(str(x["text"])) for x in buf)
        dur = float(s["end"]) - float(buf[0]["start"]) if buf else 0.0
        if buf and (tok + est_tokens(str(s["text"])) > max_tok or dur > max_seconds):
            flush()
        buf.append(s)
    if buf and (not chunks or len(buf) > overlap_segments):
        flush()
    return chunks


# --------------------------------------------------------------------------------------
# logs, tables, structured data
# --------------------------------------------------------------------------------------
_LOG_START = re.compile(r"^\s*(\[?\d{4}-\d{2}-\d{2}|\d{2}:\d{2}:\d{2}|\[?(DEBUG|INFO|WARN(ING)?|ERROR|CRITICAL|FATAL)\b)", re.I)


def chunk_log(text: str, title: str, max_tok: int = 320) -> list[Chunk]:
    entries: list[list[str]] = []
    for ln in text.splitlines():
        if not ln.strip():
            continue
        if _LOG_START.match(ln) or not entries:
            entries.append([ln])
        else:  # continuation line (stack trace, wrapped message)
            entries[-1].append(ln)
    chunks: list[Chunk] = []
    buf: list[str] = []
    tok = 0
    for e in entries:
        body = "\n".join(e)
        t = est_tokens(body)
        if buf and tok + t > max_tok:
            chunks.append(Chunk("\n".join(buf), ctx=title, meta={"section": "log"}))
            buf, tok = [], 0
        buf.append(body)
        tok += t
    if buf:
        chunks.append(Chunk("\n".join(buf), ctx=title, meta={"section": "log"}))
    return chunks


def chunk_csv(text: str, title: str, max_tok: int = 320) -> list[Chunk]:
    try:
        dialect = csv.Sniffer().sniff(text[:4096], delimiters=",;\t|")
    except csv.Error:
        dialect = csv.excel
    rows = list(csv.reader(io.StringIO(text), dialect))
    if not rows:
        return []
    header, body = rows[0], rows[1:]
    head_line = " | ".join(header)
    chunks: list[Chunk] = []
    cur: list[str] = []
    tok = est_tokens(head_line)
    first = 1

    def flush(last: int) -> None:
        nonlocal cur, tok, first
        if cur:
            chunks.append(
                Chunk(
                    text=head_line + "\n" + "\n".join(cur),
                    ctx=f"{title} > rows {first}-{last}",
                    meta={"section": f"rows {first}-{last}", "line_start": first, "line_end": last},
                )
            )
        cur, tok, first = [], est_tokens(head_line), last + 1

    for i, r in enumerate(body, start=1):
        line = " | ".join(f"{h}={v}" if len(header) == len(r) and v != "" else v for h, v in zip(header, r)) if len(header) == len(r) else " | ".join(r)
        t = est_tokens(line)
        if cur and tok + t > max_tok:
            flush(i - 1)
        cur.append(line)
        tok += t
    flush(len(body))
    return chunks


def chunk_json(text: str, title: str, max_tok: int = 320) -> list[Chunk]:
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return chunk_prose([(None, text)], title, max_tok)
    items = list(data.items()) if isinstance(data, dict) else list(enumerate(data)) if isinstance(data, list) else [("value", data)]
    chunks: list[Chunk] = []
    buf: list[str] = []
    tok = 0
    keys: list[str] = []
    for k, v in items:
        s = f"{k}: {json.dumps(v, ensure_ascii=False)}"
        t = est_tokens(s)
        if t > max_tok:
            for piece in _hard_split(s, max_tok):
                chunks.append(Chunk(piece, ctx=f"{title} > {k}", meta={"section": str(k)}))
            continue
        if buf and tok + t > max_tok:
            chunks.append(Chunk("\n".join(buf), ctx=f"{title} > {keys[0]}..{keys[-1]}", meta={"section": f"{keys[0]}..{keys[-1]}"}))
            buf, tok, keys = [], 0, []
        buf.append(s)
        keys.append(str(k))
        tok += t
    if buf:
        chunks.append(Chunk("\n".join(buf), ctx=f"{title} > {keys[0]}..{keys[-1]}", meta={"section": f"{keys[0]}..{keys[-1]}"}))
    return chunks
