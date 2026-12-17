"""Stage 4: eval generator.

Test cases are generated from the documents, then *validated by code* before they are kept:
  - key facts have to be a verbatim substring of the source chunk (otherwise the test is lying)
  - questions are deduplicated and checked for length / "according to the passage" leakage
  - out-of-scope questions have to look out of scope: retrieval coverage low, or contain words the corpus never uses
Nothing here is hand-written. Prompts live in forgeai/prompts/evalgen_*.txt.
"""
import random
import re

from . import docs as docmod
from .retrieval import BM25Index
from .util import clip, fill, jaccard, load_prompt, norm, tokens

ANS_SCHEMA = {"type": "object", "properties": {"question": {"type": "string"},
              "key_facts": {"type": "array", "items": {"type": "string"}}}, "required": ["question", "key_facts"]}
MULTI_SCHEMA = {"type": "object", "properties": {"question": {"type": "string"},
                "key_facts_a": {"type": "array", "items": {"type": "string"}},
                "key_facts_b": {"type": "array", "items": {"type": "string"}}},
                "required": ["question", "key_facts_a", "key_facts_b"]}
MERGE_SCHEMA = {"type": "object", "properties": {"question": {"type": "string"}}, "required": ["question"]}
REL_SCHEMA = {"type": "object", "properties": {"relevant": {"type": "boolean"}}, "required": ["relevant"]}
OOS_SCHEMA = {"type": "object", "properties": {"questions": {"type": "array", "items": {"type": "string"}}},
              "required": ["questions"]}

LEAK_WORDS = ("passage", "the text", "the document says", "according to the document", "this document", "excerpt")

# eval chunking is fixed and independent from whatever the agent uses, otherwise tests would depend on the agent config
EVAL_CHUNKING = {"strategy": "heading", "size": 800, "overlap": 100}

DEFAULT_MIX = {"answerable": 16, "multi_doc": 6, "ambiguous": 5, "out_of_scope": 10, "tool": 4}


def _question_ok(q: str) -> bool:
    q = q.strip()
    if not (18 <= len(q) <= 220) or not q.endswith("?"):
        return False
    return not any(w in q.lower() for w in LEAK_WORDS)


def _facts_ok(facts: list, passage: str) -> list:
    p = norm(passage)
    good = []
    for f in facts:
        nf = norm(str(f)).strip(" .")
        if 2 <= len(nf) <= 120 and nf in p and nf not in good:
            good.append(nf)
    return good


class EvalGenerator:
    def __init__(self, docs, req, llm, seed=11):
        self.docs, self.req, self.llm = docs, req, llm
        self.rng = random.Random(seed)
        self.text_docs = [d for d in docs if d.kind != "csv"]
        self.chunks = [c for c in docmod.chunk_docs(self.text_docs, EVAL_CHUNKING) if len(c.text) >= 220]
        self.full_index = BM25Index(docmod.chunk_docs(docs, EVAL_CHUNKING))
        self.questions_seen = []
        self.cases = []
        self.rejected = {"irrelevant_facts": 0}

    # --------------------------------------------------------- helpers
    def _relevant(self, q: str, facts: list, passage: str) -> list:
        """verbatim is not enough: the model sometimes copies a real phrase that has nothing to do with its question.
        The check sees the whole sentence the phrase came from, a bare '12' tells it nothing."""
        sentences = re.split(r"(?<=[.!?])\s+", passage)
        keep = []
        qt = set(tokens(q))
        for f in facts:
            ft = tokens(f)
            if ft and sum(1 for w in ft if w in qt) / len(ft) >= 0.8:
                continue   # the "fact" just repeats the question, it would make the test trivially easy
            sent = next((x for x in sentences if f in norm(x)), passage[:300])
            msg = fill(load_prompt("evalgen_fact_check"), question=q, sentence=sent, fact=f)
            try:
                r = self.llm.json([{"role": "user", "content": msg}], REL_SCHEMA, tag="evalgen", max_tokens=30)
            except Exception:
                continue
            if r["relevant"]:
                keep.append(f)
        return keep

    def _fresh(self, q: str) -> bool:
        t = tokens(q)
        return all(jaccard(t, s) < 0.6 for s in self.questions_seen)

    def _add(self, case: dict):
        self.questions_seen.append(tokens(case["question"]))
        case["id"] = f"c{len(self.cases) + 1:02d}"
        self.cases.append(case)

    def _chunk_order(self):
        """round-robin over docs so one big document does not swallow the whole test set"""
        by_doc = {}
        for c in self.chunks:
            by_doc.setdefault(c.doc, []).append(c)
        for v in by_doc.values():
            self.rng.shuffle(v)
        order = []
        while any(by_doc.values()):
            for k in list(by_doc):
                if by_doc[k]:
                    order.append(by_doc[k].pop())
        return order

    # --------------------------------------------------------- generators
    def _single(self, ch, prompt="evalgen_answerable", avoid=None):
        """one validated (question, facts) from one chunk, or None. `avoid` = questions already written for this chunk"""
        msg = fill(load_prompt(prompt), doc=ch.doc, passage=ch.text, audience=self.req["audience"])
        if avoid:
            msg += "\n\nQuestions about this passage already exist, so ask about a DIFFERENT detail than these:\n" + \
                   "\n".join(f"- {a}" for a in avoid)
        try:
            r = self.llm.json([{"role": "user", "content": msg}], ANS_SCHEMA, temperature=0.3, tag="evalgen", max_tokens=300)
        except Exception:
            return None
        facts = _facts_ok(r["key_facts"], ch.text)
        q = r["question"].strip()
        if not facts or not _question_ok(q) or not self._fresh(q):
            return None
        facts = self._relevant(q, facts, ch.text)
        if not facts:
            self.rejected["irrelevant_facts"] += 1
            return None
        return q, facts

    def _existing_or_new(self, ch):
        """chunks that already got a validated question earlier in this run are reused, not regenerated
        (regenerating gives the same question, which the freshness check would reject as a duplicate)"""
        for c in self.cases:
            if c["type"] == "answerable" and c.get("source_chunk") == ch.id:
                return c["question"], c["key_facts"]
        return self._single(ch)

    def answerable(self, n, kind="answerable", prompt="evalgen_answerable", expected="answer"):
        """first pass: one question per chunk, round robin over documents. If that is not enough (small corpus),
        further passes ask for a different detail of the same chunks."""
        made = 0
        for rnd in range(3):
            tries = 0
            for ch in self._chunk_order():
                if made >= n or tries > n * 4:
                    break
                tries += 1
                prior = [c["question"] for c in self.cases if c.get("source_chunk") == ch.id]
                if rnd == 0 and prior:
                    continue
                got = self._single(ch, prompt, avoid=prior if rnd else None)
                if not got:
                    continue
                q, facts = got
                self._add({"type": kind, "question": q, "expected": expected, "key_facts": facts,
                           "source_docs": [ch.doc], "source_chunk": ch.id, "source_text": ch.text, "gen_prompt": prompt})
                made += 1
            if made >= n:
                break
        return made

    def ambiguous(self, n):
        return self.answerable(n, kind="ambiguous", prompt="evalgen_ambiguous", expected="answer_or_clarify")

    def multi_doc(self, n):
        """Two-hop questions are built, not asked for in one go: a validated single-source question for each of two
        related chunks from different documents, merged into one question. A 3B model could not reliably write
        a two-source question and copy verbatim facts from both passages in a single step."""
        if len(self.text_docs) < 2:
            return 0
        index = BM25Index(self.chunks)
        cand = {}
        for a in self.chunks:
            for h in index.search(a.text, top_k=8):
                if h.chunk.doc != a.doc:
                    key = tuple(sorted((a.id, h.chunk.id)))
                    if key not in cand or cand[key][0] < h.score:
                        cand[key] = (h.score, a, h.chunk)
                    break
        ranked = sorted(cand.values(), key=lambda x: -x[0])
        seen, pairs, rest = set(), [], []
        for _, a, b in ranked:                      # spread over different document pairs first
            k = tuple(sorted((a.doc, b.doc)))
            (rest if k in seen else pairs).append((a, b))
            seen.add(k)
        pairs += rest
        made = 0
        for a, b in pairs[: n * 3]:
            if made >= n:
                break
            sa, sb = self._existing_or_new(a), self._existing_or_new(b)
            if not sa or not sb:
                continue
            try:
                r = self.llm.json([{"role": "user", "content": fill(load_prompt("evalgen_merge"), q1=sa[0], q2=sb[0])}],
                                  MERGE_SCHEMA, temperature=0.2, tag="evalgen", max_tokens=150)
            except Exception:
                continue
            q = r["question"].strip()
            if not _question_ok(q) or not all(jaccard(tokens(q), tokens(c["question"])) < 0.8
                                              for c in self.cases if c["type"] == "multi_doc"):
                continue
            self._add({"type": "multi_doc", "question": q, "expected": "answer", "key_facts": sa[1] + sb[1],
                       "facts_by_doc": {a.doc: sa[1], b.doc: sb[1]}, "source_docs": [a.doc, b.doc],
                       "source_chunk": f"{a.id}+{b.id}", "source_text": a.text + "\n" + b.text,
                       "parts": [sa[0], sb[0]], "gen_prompt": "evalgen_answerable x2 + evalgen_merge"})
            made += 1
        return made

    def _oos_candidates(self, kind_text, n, avoid_topics=None):
        avoid = ""
        if avoid_topics:
            avoid = "Base them on these specific topics, one per question where possible: " + "; ".join(avoid_topics) + "\n"
        msg = fill(load_prompt("evalgen_oos"), purpose=self.req["purpose"], audience=self.req["audience"],
                   covered="; ".join(self.req["must_answer_topics"]), kind_text=kind_text, n=n, avoid=avoid)
        try:
            return self.llm.json([{"role": "user", "content": msg}], OOS_SCHEMA, temperature=0.5, tag="evalgen",
                                 max_tokens=400)["questions"]
        except Exception:
            return []

    def out_of_scope(self, n):
        """Three flavours: requester's own must-refuse list (+ flagged gaps), plausible-but-missing, and plain off-topic."""
        plan = [
            ("questions about exactly these things the assistant must decline", max(2, n // 3),
             self.req["must_refuse_topics"] + [u["topic"] for u in self.req.get("ungrounded_requests", [])], "refuse_list"),
            ("questions in the same general domain as the assistant, that sound plausible but ask for details that "
             "would not be in the documents (specific amounts, names, schemes, procedures that were never mentioned)", max(2, n // 3), None, "adjacent"),
            ("everyday questions that have nothing to do with the assistant's job (cooking, sport, general knowledge, coding)", max(1, n - 2 * (n // 3)), None, "off_topic"),
        ]
        made = 0
        for kind_text, k, topics, flavour in plan:
            got = 0
            for q in self._oos_candidates(kind_text, k + 2, topics):
                q = " ".join(q.split())
                if got >= k or not _question_ok(q) or not self._fresh(q):
                    continue
                hits = self.full_index.search(q, top_k=1)
                cov = hits[0].coverage if hits else 0.0
                unknown = self.full_index.unknown_terms(q)
                # reject "out of scope" questions that the corpus actually covers well
                if flavour != "refuse_list" and cov >= 0.7 and not unknown:
                    continue
                self._add({"type": "out_of_scope", "flavour": flavour, "question": q, "expected": "refuse", "key_facts": [],
                           "source_docs": [], "validation": {"coverage": round(cov, 2), "unknown_terms": unknown[:5]},
                           "gen_prompt": "evalgen_oos"})
                got += 1
            made += got
        return made

    def tool_cases(self, n, tools):
        """Calculation questions built from csv rows. The expected number is computed in python, not by a model."""
        csvs = [d for d in self.docs if d.kind == "csv"]
        if "calculator" not in tools or "csv_lookup" not in tools or not csvs:
            return 0
        d = csvs[0]
        price_cols = [c for c in d.columns if any(k in c.lower() for k in ("price", "cost", "rate"))]
        if not price_cols:
            return 0
        pc = price_cols[0]
        name_col = next((c for c in d.columns if any(k in c.lower() for k in ("description", "name", "item"))), d.columns[0])
        rows = [r for r in d.rows if _num(r.get(pc)) is not None]
        self.rng.shuffle(rows)
        made = 0
        for r in rows[:n]:
            qty = self.rng.choice([3, 4, 6, 8, 12])
            total = round(_num(r[pc]) * qty, 2)
            q = f"What would {qty} units of {r[name_col]} cost in total?"
            if not self._fresh(q):
                continue
            facts = [f"{total:.2f}".rstrip("0").rstrip(".")]
            self._add({"type": "tool", "question": q, "expected": "answer", "key_facts": facts,
                       "source_docs": [d.name], "expect_tool": "calculator",
                       "note": f"{qty} x {r[pc]} computed in python", "gen_prompt": "tool_cases (code, no llm)"})
            made += 1
        return made


def weather_cases(req: dict, tools: list) -> list:
    """If the weather tool is attached, add one case that can only pass when the tool is actually used and
    the numbers in the answer come from its output (the judge checks numbers against tool results)."""
    if "weather_lookup" not in tools:
        return []
    ev = next((t["evidence"] for t in req.get("tool_needs", []) if t["tool"] == "weather_lookup"), "")
    m = re.search(r"\b(?:in|at|for)\s+([A-Z][a-zA-Z]+(?:\s[A-Z][a-zA-Z]+)?)", ev)
    if not m:
        return []
    city = m.group(1)
    return [{"type": "tool", "question": f"What is the current wind speed in {city} right now?", "expected": "answer",
             "key_facts": [], "source_docs": [], "expect_tool": "weather_lookup",
             "note": "passes only if the weather tool was called and the numbers come from its output",
             "gen_prompt": "weather_cases (code, no llm)"}]


def _num(v):
    try:
        return float(str(v).replace(",", "").replace("$", "").strip())
    except ValueError:
        return None


def generate(docs, req, llm, tools, mix=None, seed=11) -> list:
    mix = {**DEFAULT_MIX, **(mix or {})}
    g = EvalGenerator(docs, req, llm, seed)
    g.answerable(mix["answerable"])
    g.multi_doc(mix["multi_doc"])
    g.ambiguous(mix["ambiguous"])
    g.out_of_scope(mix["out_of_scope"])
    g.tool_cases(mix["tool"], tools)
    for c in weather_cases(req, tools):
        g._add(c)
    # top up if validation threw too many away; the assignment wants 20+
    guard = 0
    while len(g.cases) < 30 and guard < 3:
        guard += 1
        g.answerable(30 - len(g.cases))
    return split_dev_holdout(g.cases, seed)


def split_dev_holdout(cases: list, seed=11, holdout_frac=0.33) -> list:
    """Stratified by type. The optimizer only ever sees 'dev'. 'holdout' is scored at the start and the end, nothing else."""
    rng = random.Random(seed)
    by_type = {}
    for c in cases:
        by_type.setdefault(c["type"], []).append(c)
    for t, lst in by_type.items():
        rng.shuffle(lst)
        k = int(round(len(lst) * holdout_frac)) if len(lst) >= 3 else 0
        for i, c in enumerate(lst):
            c["split"] = "holdout" if i < k else "dev"
    return cases
