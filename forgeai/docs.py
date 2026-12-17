"""Loading a folder of documents and cutting them into chunks."""
import csv
import io
import re
from dataclasses import dataclass, field
from pathlib import Path

SUPPORTED = {".pdf", ".txt", ".md", ".csv"}

HEADING_RE = re.compile(r"^(?:#{1,4}\s+(?P<md>.+)|(?P<num>\d+(?:\.\d+)*\.?\s+[A-Z][^.!?;:]{2,80})|(?P<caps>[A-Z][A-Z0-9 &/,\-]{4,60}))$")


@dataclass
class Doc:
    name: str
    path: str
    kind: str
    text: str
    rows: list = field(default_factory=list)      # only for csv
    columns: list = field(default_factory=list)   # only for csv


@dataclass
class Chunk:
    id: str
    doc: str
    section: str
    text: str

    @property
    def index_text(self) -> str:
        return f"{self.doc} {self.section} {self.text}"

    @property
    def display(self) -> str:
        sec = f" > {self.section}" if self.section else ""
        return f"[{self.doc}{sec}]\n{self.text}"


# ---------------- loading ----------------

def load_folder(folder) -> list:
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"document folder not found: {folder}")
    docs = []
    for p in sorted(folder.rglob("*")):
        if p.is_file() and p.suffix.lower() in SUPPORTED:
            d = load_file(p, base=folder)
            if d and (d.text.strip() or d.rows):
                docs.append(d)
    if not docs:
        raise ValueError(f"no readable documents (pdf/txt/md/csv) in {folder}")
    return docs


def load_file(p: Path, base: Path = None) -> Doc:
    name = str(p.relative_to(base)).replace("\\", "/") if base else p.name
    ext = p.suffix.lower()
    if ext == ".pdf":
        return Doc(name, str(p), "pdf", _read_pdf(p))
    if ext == ".csv":
        raw = p.read_text(encoding="utf-8-sig", errors="replace")
        rows = list(csv.DictReader(io.StringIO(raw)))
        cols = list(rows[0].keys()) if rows else []
        return Doc(name, str(p), "csv", raw, rows=rows, columns=cols)
    return Doc(name, str(p), ext.lstrip("."), p.read_text(encoding="utf-8", errors="replace"))


def _read_pdf(p: Path) -> str:
    from pypdf import PdfReader
    reader = PdfReader(str(p))
    pages = [(pg.extract_text() or "") for pg in reader.pages]
    return _unwrap("\n".join(pages))


def _is_heading(line: str) -> bool:
    line = line.strip()
    return bool(line) and bool(HEADING_RE.match(line)) and len(line.split()) <= 12


def _unwrap(text: str) -> str:
    """pdf extraction gives hard-wrapped lines. Glue paragraph lines back together, keep headings/bullets on their own."""
    out, cur = [], ""
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            if cur:
                out.append(cur)
                cur = ""
            continue
        bullet = re.match(r"^([\u2022\-\*]|\d+[\.\)])\s+", line) and not _is_heading(line)
        if _is_heading(line) or bullet:
            if cur:
                out.append(cur)
            cur = line
            if _is_heading(line):
                out.append(cur)
                cur = ""
            continue
        cur = f"{cur} {line}".strip() if cur else line
    if cur:
        out.append(cur)
    return "\n".join(out)


# ---------------- profile (what the intake stage looks at) ----------------

def profile(docs: list) -> dict:
    items = []
    for d in docs:
        heads = [l.strip().lstrip("# ") for l in d.text.splitlines() if _is_heading(l)] if d.kind != "csv" else []
        item = {"name": d.name, "kind": d.kind, "chars": len(d.text), "headings": heads[:25]}
        if d.kind == "csv":
            item["columns"] = d.columns
            item["rows"] = len(d.rows)
            item["sample_rows"] = d.rows[:2]
        else:
            item["preview"] = re.sub(r"\s+", " ", d.text[:350]).strip()
        items.append(item)
    return {"n_docs": len(docs), "total_chars": sum(len(d.text) for d in docs), "docs": items,
            "has_csv": any(d.kind == "csv" for d in docs)}


def profile_text(prof: dict) -> str:
    lines = []
    for it in prof["docs"]:
        if it["kind"] == "csv":
            lines.append(f"- {it['name']} (csv, {it['rows']} rows) columns: {', '.join(it['columns'])}")
        else:
            h = "; ".join(it["headings"][:10]) or "no clear headings"
            lines.append(f"- {it['name']} ({it['kind']}, {it['chars']} chars) sections: {h}\n    starts: {it['preview'][:220]}")
    return "\n".join(lines)


# ---------------- chunking ----------------

def _split_sentences(text: str) -> list:
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\u2022\-])", text.strip())
    return [p.strip() for p in parts if p.strip()]


def _pack(sentences: list, size: int, overlap: int) -> list:
    """greedy window over sentences, carrying the tail of the previous window as overlap"""
    out, cur = [], []
    cur_len = 0
    for s in sentences:
        if cur and cur_len + len(s) + 1 > size:
            out.append(" ".join(cur))
            tail, tl = [], 0
            for prev in reversed(cur):
                if tl + len(prev) > overlap:
                    break
                tail.insert(0, prev)
                tl += len(prev) + 1
            cur, cur_len = tail, tl
        cur.append(s)
        cur_len += len(s) + 1
    if cur:
        out.append(" ".join(cur))
    return [o for o in out if o.strip()]


def _sections(doc: Doc) -> list:
    secs, title, buf = [], "", []
    for line in doc.text.splitlines():
        if _is_heading(line):
            if buf:
                secs.append((title, "\n".join(buf).strip()))
            title, buf = line.strip().lstrip("# ").strip(), []
        else:
            buf.append(line)
    if buf:
        secs.append((title, "\n".join(buf).strip()))
    return [(t, b) for t, b in secs if b]


def chunk_doc(doc: Doc, cfg: dict) -> list:
    strategy = cfg.get("strategy", "heading")
    size, overlap = int(cfg.get("size", 700)), int(cfg.get("overlap", 100))
    chunks = []
    if doc.kind == "csv":
        key = doc.columns[0] if doc.columns else ""
        for i, row in enumerate(doc.rows):
            body = "; ".join(f"{k}: {v}" for k, v in row.items())
            chunks.append(Chunk(f"{doc.name}#r{i}", doc.name, str(row.get(key, i)), body))
        return chunks
    if strategy == "heading":
        secs = _sections(doc) or [("", doc.text)]
        # glue tiny sections onto the next one so we don't get 80 char chunks
        merged, carry_t, carry_b = [], "", ""
        for t, b in secs:
            if carry_b:
                t, b = (carry_t or t), carry_b + " " + b
                carry_t, carry_b = "", ""
            if len(b) < 140:
                carry_t, carry_b = t, b
                continue
            merged.append((t, b))
        if carry_b:
            merged.append((carry_t, carry_b))
        n = 0
        for t, b in merged:
            pieces = [b.replace("\n", " ")] if len(b) <= size else _pack(_split_sentences(b.replace("\n", " ")), size, overlap)
            for p in pieces:
                chunks.append(Chunk(f"{doc.name}#{n}", doc.name, t, p))
                n += 1
        return chunks
    # fixed
    body = re.sub(r"\s+", " ", doc.text)
    for n, p in enumerate(_pack(_split_sentences(body), size, overlap)):
        chunks.append(Chunk(f"{doc.name}#{n}", doc.name, "", p))
    return chunks


def chunk_docs(docs: list, cfg: dict) -> list:
    out = []
    for d in docs:
        out.extend(chunk_doc(d, cfg))
    return out
