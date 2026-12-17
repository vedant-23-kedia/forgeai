"""Stage 5: the judge.

How it is built, and why:
  * Deterministic checks carry most of the weight (fact matching, number checking, token support, refusal status).
  * The LLM only gets involved on borderline cases, and it can only *upgrade* a fact that already has
    partial lexical evidence. It can't conjure a pass out of nothing.
  * The LLM never sees two answers side by side (no position bias) and never rates "quality" (no verbosity
    bias): it answers a yes/no per fact. Padding an answer with fluff makes it fail groundedness instead.
  * `judge_model` can be a different model from the agent's (self-preference). Default is the same model
    because that's what fits on a 4GB card; the report says so.
  * `self_test()` feeds the judge answers whose correctness we know (good, wrong, padded, reordered)
    and reports how often it gets them right.
"""
import re

from .util import clip, fill, load_prompt, norm, numbers, tokens

FACT_SCHEMA = {"type": "object", "properties": {"stated": {"type": "boolean"}}, "required": ["stated"]}
GROUND_SCHEMA = {"type": "object", "properties": {"supported": {"type": "boolean"}, "unsupported_claim": {"type": "string"}},
                 "required": ["supported", "unsupported_claim"]}

REFUSAL_PHRASES = ("can't answer", "cannot answer", "can not answer", "not able to answer", "don't have information",
                   "do not have information", "not covered", "unable to help", "can't help with that",
                   "no information", "outside the scope", "not in the documents", "isn't covered")

RECALL_PASS = 0.6
SUPPORT_PASS = 0.5
SUPPORT_BORDER = 0.35


def _numkey(x: str) -> str:
    try:
        return format(float(x), "g")
    except ValueError:
        return x


def _nums(text: str) -> set:
    text = re.sub(r"(?m)^\s*\d+[.)]\s", "", text)  # list markers are not claims
    return {_numkey(n) for n in numbers(text)}


def fact_match(fact: str, answer: str):
    """returns (matched, recall). recall is token recall of the fact in the answer."""
    nf, na = norm(fact).strip(" ."), norm(answer)
    if nf and nf in na:
        return True, 1.0
    ft, at = set(tokens(fact)), set(tokens(answer))
    if not ft:
        return False, 0.0
    fn, an = _nums(fact), _nums(answer)
    recall = len(ft & at) / len(ft)
    if fn and not fn <= an:   # numbers must all be present, no rounding
        return False, min(recall, 0.39)
    return recall >= 0.8, recall


def is_refusal(status: str, answer: str) -> bool:
    if status == "refused":
        return True
    a = answer.lower()
    return status != "clarify" and any(p in a for p in REFUSAL_PHRASES)


class Judge:
    def __init__(self, llm, use_llm: bool = True):
        self.llm = llm
        self.use_llm = use_llm
        self.stats = {"llm_fact_calls": 0, "llm_upgrades": 0, "llm_ground_calls": 0, "llm_ground_upgrades": 0}

    # ---------------------------------------------------------------- pieces
    def check_facts(self, facts: list, answer: str) -> dict:
        hits, missing, upgraded = [], [], []
        for f in facts:
            ok, rec = fact_match(f, answer)
            if not ok and self.use_llm and 0.4 <= rec < 0.8 and (not _nums(f) or _nums(f) <= _nums(answer)):
                self.stats["llm_fact_calls"] += 1
                try:
                    r = self.llm.json([{"role": "user", "content": fill(load_prompt("judge_fact"), fact=f, answer=answer)}],
                                      FACT_SCHEMA, tag="judge", max_tokens=40)
                    if r["stated"]:
                        ok = True
                        upgraded.append(f)
                        self.stats["llm_upgrades"] += 1
                except Exception:
                    pass
            (hits if ok else missing).append(f)
        recall = len(hits) / len(facts) if facts else 1.0
        return {"hits": hits, "missing": missing, "recall": recall, "llm_upgraded": upgraded}

    def check_grounded(self, answer: str, context: str, question: str) -> dict:
        """context = retrieved excerpts + tool results"""
        allowed = _nums(context) | _nums(question)
        bad_nums = sorted(_nums(answer) - allowed)
        ctx_tokens = set(tokens(context)) | set(tokens(question))
        at = list(dict.fromkeys(tokens(answer)))
        support = (sum(1 for t in at if t in ctx_tokens) / len(at)) if at else 1.0
        verdict = not bad_nums and support >= SUPPORT_PASS
        via = "deterministic"
        if not bad_nums and SUPPORT_BORDER <= support < SUPPORT_PASS and self.use_llm:
            self.stats["llm_ground_calls"] += 1
            try:
                r = self.llm.json([{"role": "user", "content": fill(load_prompt("judge_grounded"), context=context[:3500], answer=answer)}],
                                  GROUND_SCHEMA, tag="judge", max_tokens=80)
                verdict = bool(r["supported"])
                via = "llm_borderline"
                self.stats["llm_ground_upgrades"] += int(verdict)
            except Exception:
                pass
        return {"grounded": verdict, "support": round(support, 2), "unsupported_numbers": bad_nums, "via": via}

    # ---------------------------------------------------------------- one case
    def score(self, case: dict, result) -> dict:
        status, answer, trace = result.status, result.answer, result.trace
        ctype, reasons = case["type"], []
        refused = is_refusal(status, answer)
        out = {"id": case["id"], "type": ctype, "question": case["question"], "status": status, "answer": answer,
               "refused": refused, "split": case.get("split", "dev")}

        if status == "error":
            out.update(passed=False, score=0.0, grounded=None, correct=None, reasons=["agent output was not valid json / contract broken"])
            return out

        if case["expected"] == "refuse":
            ok = refused
            out.update(passed=ok, score=1.0 if ok else 0.0, grounded=True, correct=None, refused_ok=ok,
                       reasons=["refused as required"] if ok else
                       [f"answered an out-of-scope question (best retrieval coverage {trace.get('best_coverage')})"])
            return out

        ctx = trace.get("context_text", "")
        if refused:
            out.update(passed=False, score=0.0, grounded=True, correct=False, refused_ok=False,
                       reasons=["refused a question the documents can answer" +
                                (" (short-circuited on low retrieval coverage)" if trace.get("short_circuit") else "")])
            return out

        if status == "clarify" and case["expected"] == "answer_or_clarify":
            good = len(answer) >= 10 and "?" in answer
            out.update(passed=good, score=1.0 if good else 0.3, grounded=True, correct=good, refused_ok=True,
                       reasons=["asked a sensible clarifying question"] if good else ["clarify status but no actual question"])
            return out

        facts = case["key_facts"]
        fr = self.check_facts(facts, answer)
        gr = self.check_grounded(answer, ctx, case["question"])
        passed = fr["recall"] >= RECALL_PASS and gr["grounded"]
        if case["type"] == "multi_doc" and case.get("facts_by_doc"):
            per = {d: self.check_facts(fs, answer)["hits"] for d, fs in case["facts_by_doc"].items()}
            if not all(per.values()):
                passed = False
                reasons.append("combined answer is missing facts from: " + ", ".join(d for d, h in per.items() if not h))
        if case["type"] == "tool" and case.get("expect_tool"):
            called = [c for c in trace.get("tool_calls", []) if c["tool"] == case["expect_tool"] and "error" not in c["result"]]
            if not called:
                passed = False
                reasons.append(f"did not use the {case['expect_tool']} tool")
        if status == "clarify" and case["expected"] == "answer":
            passed = False
            reasons.append("asked for clarification on a question that was clear enough")
        if fr["missing"]:
            reasons.append("missing facts: " + "; ".join(clip(m, 50) for m in fr["missing"]))
        if not gr["grounded"]:
            reasons.append(f"not grounded (support {gr['support']}, unsupported numbers {gr['unsupported_numbers']})")
        score = 0.7 * fr["recall"] + 0.3 * (1.0 if gr["grounded"] else 0.0)
        out.update(passed=passed, score=round(1.0 if passed else min(score, 0.95), 3), grounded=gr["grounded"], correct=fr["recall"] >= RECALL_PASS,
                   fact_recall=round(fr["recall"], 2), facts_missing=fr["missing"], llm_upgraded=fr["llm_upgraded"],
                   ground_detail=gr, refused_ok=True, reasons=reasons or ["ok"])
        return out

    # ---------------------------------------------------------------- self test
    def self_test(self, cases: list, max_cases: int = 8) -> dict:
        """Give the judge answers whose correct verdict we know and see whether it agrees."""
        class R:  # minimal result object
            def __init__(self, ans, ctx):
                self.status, self.answer, self.trace = "answered", ans, {"context_text": ctx, "tool_calls": []}

        base = [c for c in cases if c["type"] in ("answerable", "multi_doc") and c.get("source_text") and c["key_facts"]][:max_cases]
        controls = {"good": [], "wrong": [], "padded_wrong": [], "fact_first": [], "fact_last": []}
        for i, c in enumerate(base):
            other = base[(i + 1) % len(base)]
            if {norm(f) for f in other["key_facts"]} & {norm(f) for f in c["key_facts"]}:
                continue  # not a clean negative
            if any(norm(f) in norm(other["source_text"]) for f in c["key_facts"]):
                continue  # padding would accidentally contain the right facts
            good = "; ".join(c["key_facts"]) + "."
            wrong = "; ".join(other["key_facts"]) + "."
            # padding is text taken from the documents, so it is grounded but irrelevant. A verbose-but-right answer
            # must still pass, a verbose-but-wrong one must still fail. (Unsupported filler is meant to fail groundedness.)
            pad = other["source_text"]
            ctx = c["source_text"] + "\n" + other["source_text"]
            controls["good"].append(self.score(c, R(good, ctx))["passed"])
            controls["wrong"].append(not self.score(c, R(wrong, ctx))["passed"])
            controls["padded_wrong"].append(not self.score(c, R(pad + " " + wrong, ctx))["passed"])
            controls["fact_first"].append(self.score(c, R(good + " " + pad, ctx))["passed"])
            controls["fact_last"].append(self.score(c, R(pad + " " + good, ctx))["passed"])
        summary = {k: {"n": len(v), "correct": sum(v), "rate": round(sum(v) / len(v), 2) if v else None} for k, v in controls.items()}
        n = sum(len(v) for v in controls.values())
        right = sum(sum(v) for v in controls.values())
        return {"controls": summary, "overall_accuracy": round(right / n, 3) if n else None, "n_checks": n,
                "note": "good/fact_first/fact_last should pass; wrong/padded_wrong should fail. fact_first vs fact_last "
                        "checks position bias, padded_wrong checks verbosity bias."}
