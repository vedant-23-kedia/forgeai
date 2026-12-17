"""Small helpers shared by every stage: prompt loading, text normalising, json io."""
import json
import re
from pathlib import Path

PROMPT_DIR = Path(__file__).parent / "prompts"


def load_prompt(name: str) -> str:
    return (PROMPT_DIR / f"{name}.txt").read_text(encoding="utf-8")


def fill(template: str, **kw) -> str:
    # not using str.format because the prompts are full of json braces
    for k, v in kw.items():
        template = template.replace("{{" + k + "}}", str(v))
    return template


# ---------- text normalising / tokenising ----------

STOPWORDS = set("""
a an and are as at be been being but by can could did do does doing for from had has have having he her hers him his
how i if in into is it its me more most my no nor not of off on once only or other our ours out over own per same she
should so some such than that the their theirs them then there these they this those through to too under until up us
very was we were what when where which while who whom whose why will with would you your yours
please tell explain give want need know get got also just any anyone someone something about between across within
many much often long kind sort exactly really actually possible allowed
""".split())

_NUM_RE = re.compile(r"\d+(?:\.\d+)?")


def norm(s: str) -> str:
    s = s.lower()
    s = s.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')
    s = s.replace("\u2013", "-").replace("\u2014", "-").replace("\u00a0", " ")
    s = re.sub(r"(?<=\d),(?=\d{3})", "", s)  # 1,000 -> 1000
    return re.sub(r"\s+", " ", s).strip()


def stem(w: str) -> str:
    """crude on purpose: strip common suffixes, drop a trailing e, cut at 6 chars.
    approve/approves/approved/approval all land on 'approv', which is what we want for keyword retrieval."""
    if w.isdigit() or len(w) <= 3:
        return w
    if w.endswith("ies") and len(w) > 4:
        w = w[:-3] + "y"
    elif w.endswith("sses"):
        w = w[:-2]
    elif w.endswith("ing") and len(w) > 5:
        w = w[:-3]
    elif w.endswith("ed") and len(w) > 4:
        w = w[:-2]
    elif w.endswith("s") and not w.endswith("ss") and len(w) > 3:
        w = w[:-1]
    if w.endswith("e") and len(w) > 4:
        w = w[:-1]
    return w[:6]


def tokens(text: str, drop_stop: bool = True) -> list:
    out = []
    for w in re.findall(r"\d+(?:\.\d+)?|[a-z][a-z'\-]*", norm(text)):
        w = w.strip("'-")
        if not w:
            continue
        if drop_stop and w in STOPWORDS:
            continue
        out.append(stem(w))
    return out


def numbers(text: str) -> list:
    return _NUM_RE.findall(norm(text))


def jaccard(a, b) -> float:
    a, b = set(a), set(b)
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


# ---------- json io ----------

def write_json(path, obj):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_jsonl(path, rows):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(path):
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def clip(s: str, n: int = 160) -> str:
    s = re.sub(r"\s+", " ", s or "").strip()
    return s if len(s) <= n else s[: n - 1] + "…"
