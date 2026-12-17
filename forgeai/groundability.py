"""Stage 2: groundability guard (and the tool selector, since the two are linked).

For each thing the brief asks for we check whether the documents can really back it up.
Two signals have to agree before something counts as supported:
  1. retrieval coverage: how much of the topic's vocabulary appears in the best matching chunk
  2. an LLM verdict that has to quote evidence, and the quote is checked against the text

If the model says "supported" but cannot produce a quote that exists in the excerpts, we do not believe it.
"""
import re

from . import docs as docmod
from .retrieval import BM25Index
from .tools import REGISTRY
from .util import clip, fill, load_prompt, norm, tokens

TOPICS_SCHEMA = {
    "type": "object",
    "properties": {"topics": {"type": "array", "items": {
        "type": "object",
        "properties": {
            "topic": {"type": "string"},
            "quote": {"type": "string"},
        },
        "required": ["topic", "quote"]}}},
    "required": ["topics"],
}
CHECK_SCHEMA = {
    "type": "object",
    "properties": {"verdict": {"type": "string", "enum": ["supported", "partial", "unsupported"]},
                   "evidence_quote": {"type": "string"}, "missing": {"type": "string"}},
    "required": ["verdict", "evidence_quote", "missing"],
}
TOOL_SCHEMA = {
    "type": "object",
    "properties": {"sentence_number": {"type": "integer"}, "reason": {"type": "string"}},
    "required": ["sentence_number", "reason"],
}
CONFIRM_SCHEMA = {"type": "object", "properties": {"asks_for_it": {"type": "boolean"}}, "required": ["asks_for_it"]}

COV_HI, COV_LO, COV_PARTIAL = 0.30, 0.15, 0.55


def _scope_text(req: dict) -> str:
    return "Scope: " + "; ".join(req["scope"]) + "\nMust answer: " + "; ".join(req["must_answer_topics"])


def _quote_in(quote: str, *texts) -> bool:
    """Is the quote really from these texts? Exact substring, or (small models drop a comma or a word) at least
    85% of its words, and at least 4 of them, appear in the text. Invented quotes fail both."""
    q = norm(quote)
    if len(q) < 6:
        return False
    if any(q in norm(t) for t in texts):
        return True
    qt = tokens(quote)
    if len(qt) < 4:
        return False
    src = set()
    for t in texts:
        src |= set(tokens(t))
    return sum(1 for w in qt if w in src) / len(qt) >= 0.85


# ------------------------------------------------------------------ tool selection

def _sentences(req: dict) -> list:
    parts = []
    for sent in re.split(r"(?<=[.!?])\s+", req["brief"].strip()):
        parts.append(sent)
        clauses = re.split(r",\s+(?:and|or|but)\s+|;\s+", sent)   # a request is often one clause of a longer sentence
        if len(clauses) > 1:
            parts += clauses
    parts += [f"Scope: {x}" for x in req["scope"]] + [f"Must answer: {x}" for x in req["must_answer_topics"]]
    return [p.strip() for p in parts if len(p.strip()) > 8]


def select_tools(req: dict, prof: dict, llm) -> dict:
    """For every registry tool, ask a narrow yes/no about each sentence of the brief and requirements:
    'does THIS sentence ask for THIS ability?'. A tool is attached only if some sentence says yes, and that sentence is
    stored as the evidence. (Asking the model 'is this tool needed overall' or to pick/quote a sentence did not work
    on a 3B model, it answered 'no' or 'none' to everything. Many tiny questions do.)"""
    sents = _sentences(req)
    chosen, decisions = [], []
    for name, spec in REGISTRY.items():
        if spec["requires_csv"] and not prof["has_csv"]:
            decisions.append({"tool": name, "attached": False, "reason": "no csv file in the document folder"})
            continue
        found = None
        for t in sents:
            c = llm.json([{"role": "user", "content": fill(load_prompt("tool_confirm"), quote=t, needs=spec["needs"])}],
                         CONFIRM_SCHEMA, tag="tools", max_tokens=30)
            if c["asks_for_it"]:
                found = t
                break
        decisions.append({"tool": name, "attached": bool(found), "evidence": found or "",
                          "reason": "a sentence in the brief asks for it" if found else "no sentence in the brief asks for this"})
        if found:
            chosen.append(name)
    return {"tools": chosen, "decisions": decisions}


# ------------------------------------------------------------------ groundability

def _union_coverage(index, topic: str, hits: list) -> float:
    """share of the topic's (idf weighted) words found anywhere in the top 3 chunks. A topic like 'supplier terms'
    can legitimately spread over a couple of chunks, so best-single-chunk coverage would be unfair to it."""
    terms = list(dict.fromkeys(tokens(topic)))
    if not terms or not hits:
        return 0.0
    seen = set()
    for h in hits:
        seen |= set(tokens(h.chunk.index_text))
    total = sum(index.idf_of(t) for t in terms)
    return sum(index.idf_of(t) for t in terms if t in seen) / total if total else 0.0


def _tool_covering(topic: str, quote: str, tool_sel: dict):
    """A topic counts as tool-covered if most of its own words (60%+, at least 2 words) are in the evidence sentence
    of an attached tool. Measured on the topic's words, not the evidence's, because evidence sentences are long and
    would otherwise 'cover' almost any short topic."""
    t = set(tokens(topic))
    if len(t) < 2:
        return None
    for d in tool_sel["decisions"]:
        if not d["attached"]:
            continue
        e = set(tokens(d["evidence"]))
        if len(t & e) >= 2 and len(t & e) / len(t) >= 0.6:
            return d["tool"]
    return None


def check_groundability(req: dict, docs: list, tool_sel: dict, llm) -> dict:
    chunks = docmod.chunk_docs(docs, {"strategy": "heading", "size": 800, "overlap": 100})
    index = BM25Index(chunks)

    msg = fill(load_prompt("topics_extract"), brief=req["brief"], scope=_scope_text(req))
    topics = llm.json([{"role": "user", "content": msg}], TOPICS_SCHEMA, tag="ground", max_tokens=700)["topics"][:8]

    results = []
    for t in topics:
        topic, quote = t["topic"].strip(), t["quote"]
        tool = _tool_covering(topic, quote, tool_sel)
        hits = index.search(topic, top_k=3) or index.search(topic + " " + quote, top_k=3)
        cov = _union_coverage(index, topic, hits)
        excerpts = "\n\n".join(h.chunk.display for h in hits) or "(nothing found)"
        v = llm.json([{"role": "user", "content": fill(load_prompt("groundability_check"), topic=topic, excerpts=excerpts)}],
                     CHECK_SCHEMA, tag="ground", max_tokens=250)
        quote_ok = _quote_in(v["evidence_quote"], excerpts)
        verdict = v["verdict"]
        if verdict in ("supported", "partial") and not quote_ok:
            verdict = "unsupported" if cov < COV_HI else "partial"  # unverifiable claim, downgrade
        if cov < COV_LO:
            status = "unsupported"
        elif verdict == "supported" and cov >= COV_HI:
            status = "supported"
        elif verdict == "unsupported" and cov < COV_HI:
            status = "unsupported"
        elif cov < COV_PARTIAL:
            # the model hedges with "partial" but fewer than half of the topic's key words appear anywhere
            # near each other in the documents. In practice that means a neighbouring word matched ("annual"), not the topic.
            status = "unsupported"
        else:
            status = "partial"
        reason = {
            "supported": f"documents cover it (coverage {cov:.2f}, quote verified)",
            "partial": f"only partly covered (coverage {cov:.2f}); {clip(v['missing'], 120)}",
            "unsupported": f"nothing usable in the documents (coverage {cov:.2f}); {clip(v['missing'], 120)}",
        }[status]
        if tool and status != "supported":
            reason = f"handled by the {tool} tool (documents alone: {status}, coverage {cov:.2f})"
            status = "tool"
        results.append({"topic": topic, "quote": quote, "status": status, "coverage": round(cov, 3), "tool": tool,
                        "evidence": v["evidence_quote"] if quote_ok else "", "reason": reason,
                        "top_chunk": hits[0].chunk.id if hits else None})

    # consistency: "salary band and annual bonus" cannot be supported if "salary band" alone was not
    bad_sets = [set(tokens(r["topic"])) for r in results if r["status"] == "unsupported"]
    for r in results:
        if r["status"] in ("supported", "partial") and any(b and b <= set(tokens(r["topic"])) for b in bad_sets):
            r["status"] = "unsupported"
            r["reason"] = "contains a request the documents do not support (" + r["reason"] + ")"
    unsupported = [r for r in results if r["status"] == "unsupported"]
    partial = [r for r in results if r["status"] == "partial"]
    abort = bool(results) and len(unsupported) / len(results) >= 0.7
    return {"topics": results, "unsupported": unsupported, "partial": partial, "abort": abort}


def apply_to_requirements(req: dict, ground: dict, tool_sel: dict) -> dict:
    """Write what the guard found back into the requirements so later stages (and the human) see it."""
    req["ungrounded_requests"] = [{"topic": r["topic"], "status": r["status"], "reason": r["reason"]}
                                  for r in ground["unsupported"]]
    req["partially_supported"] = [{"topic": r["topic"], "reason": r["reason"]} for r in ground["partial"]]
    req["tool_needs"] = [{"tool": d["tool"], "evidence": d["evidence"]} for d in tool_sel["decisions"] if d["attached"]]
    # anything we can't ground goes on the refuse list, and out of the must-answer list
    bad = {r["topic"].lower() for r in ground["unsupported"]}
    req["must_answer_topics"] = [t for t in req["must_answer_topics"] if t.lower() not in bad]
    for r in ground["unsupported"]:
        if r["topic"] not in req["must_refuse_topics"]:
            req["must_refuse_topics"].append(r["topic"])
    return req
