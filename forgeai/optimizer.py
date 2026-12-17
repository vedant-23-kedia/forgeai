"""Stage 6: critic-optimizer loop.

evaluate (dev set only) -> classify failures -> pick targeted fixes for the biggest failure categories
-> re-evaluate -> keep the change only if it did not make things worse, otherwise roll it back.

Max 3 iterations is a hard constant, not something the model gets to decide.
Every iteration (including rejected ones) is appended to the iteration log.
"""
import copy

from . import generator
from .evaluate import CATEGORIES, run_eval
from .llm import BudgetExceeded
from .runtime import Agent
from .util import clip, fill, jaccard, load_prompt, tokens

MAX_ITERATIONS = 3
SEVERITY = ["hallucination", "wrong_refusal", "retrieval_miss", "prompt_defect"]
MIN_GAIN = 0.02   # an iteration that gains less than this (in pass rate) is not "paying for itself"

STYLE_SCHEMA = {"type": "object", "properties": {"answer_style": {"type": "string"}}, "required": ["answer_style"]}
EXAMPLES_SCHEMA = {"type": "object", "properties": {"questions": {"type": "array", "items": {"type": "string"}}},
                   "required": ["questions"]}

REFUSAL_RULES = (
    "Refuse when the excerpts only mention the topic in passing. Do not fill gaps with general knowledge, "
    "common practice or what 'usually' happens in companies. Specific amounts, names, dates and procedures "
    "must appear in the excerpts, otherwise refuse."
)
SOFT_REFUSAL_RULES = (
    "Only refuse when none of the excerpts is relevant. If the excerpts contain part of the answer, give that "
    "part and say what is not covered. A question that is worded loosely or uses everyday words for a policy term "
    "is still a question about that policy, so answer it."
)
STRICT_GROUNDING = (
    "Every number, duration, amount and condition in your answer must be copied from the excerpts. "
    "If you are unsure about a figure, leave it out. Do not add examples, tips or background from outside the excerpts."
)
FACT_COVERAGE = (
    "Before you write the answer, check the question for every condition it asks about (who, which type, how long, "
    "what approval) and make sure the answer states the excerpt's rule for each of them."
)


# ------------------------------------------------------------------ fix operators
# each returns (new_definition, description) or None when it is not applicable / already applied

def _done(defn, name):
    return name in defn.get("applied_fixes", [])


def _mark(defn, name):
    defn.setdefault("applied_fixes", []).append(name)


def fix_raise_top_k(defn, ctx):
    r = defn["retrieval"]
    if _done(defn, "raise_top_k") or r["top_k"] >= 9:
        return None
    old = r["top_k"]
    r["top_k"] = min(9, old + 3)
    r["max_context_chars"] = max(r.get("max_context_chars", 3800), 5200)
    _mark(defn, "raise_top_k")
    return defn, f"retrieval.top_k {old} -> {r['top_k']} (and context budget raised so the extra chunks fit)"


def fix_smaller_chunks(defn, ctx):
    c = defn["retrieval"]["chunking"]
    if _done(defn, "smaller_chunks") or c["size"] <= 400:
        return None
    old = c["size"]
    c["size"] = max(400, int(old * 0.65))
    c["overlap"] = min(c["overlap"] + 40, 200)
    _mark(defn, "smaller_chunks")
    return defn, f"chunk size {old} -> {c['size']} chars, overlap {c['overlap']} (more focused chunks rank better)"


def fix_query_rewrite(defn, ctx):
    if defn["retrieval"].get("query_rewrite") or _done(defn, "query_rewrite"):
        return None
    defn["retrieval"]["query_rewrite"] = True
    _mark(defn, "query_rewrite")
    return defn, "turned on query expansion (model adds the formal/synonym terms a policy would use before searching)"


def fix_lower_min_coverage(defn, ctx):
    r = defn["retrieval"]
    if r["min_coverage"] <= 0.12 or _done(defn, "lower_min_coverage"):
        return None
    old = r["min_coverage"]
    r["min_coverage"] = round(max(0.10, old - 0.12), 2)
    _mark(defn, "lower_min_coverage")
    return defn, f"retrieval.min_coverage {old} -> {r['min_coverage']} (fewer questions refused before reaching the model)"


def fix_raise_min_coverage(defn, ctx):
    r = defn["retrieval"]
    if r["min_coverage"] >= 0.6 or _done(defn, "raise_min_coverage"):
        return None
    old = r["min_coverage"]
    r["min_coverage"] = round(min(0.6, old + 0.15), 2)
    _mark(defn, "raise_min_coverage")
    return defn, f"retrieval.min_coverage {old} -> {r['min_coverage']} (weakly supported questions are refused without calling the model)"


def fix_strict_grounding(defn, ctx):
    s = defn["system_prompt_sections"]
    if _done(defn, "strict_grounding"):
        return None
    s["extra_rules"] = (s.get("extra_rules", "") + "\n" + STRICT_GROUNDING + "\n" + REFUSAL_RULES).strip()
    _mark(defn, "strict_grounding")
    return defn, "added strict grounding + 'refuse when only mentioned in passing' rules to the extra_rules section"


def fix_soft_refusal(defn, ctx):
    s = defn["system_prompt_sections"]
    if _done(defn, "soft_refusal"):
        return None
    s["extra_rules"] = (s.get("extra_rules", "") + "\n" + SOFT_REFUSAL_RULES).strip()
    _mark(defn, "soft_refusal")
    return defn, "added 'refuse only if nothing relevant, partial answers are fine' rule to extra_rules"


def fix_refusal_examples(defn, ctx):
    """Two worked refusal examples. Questions are newly generated and checked not to resemble any eval question."""
    if _done(defn, "refusal_examples"):
        return None
    req, llm = ctx["req"], ctx["llm"]
    eval_toks = [tokens(c["question"]) for c in ctx["all_cases"]]
    msg = fill(load_prompt("critic_refusal_examples"), purpose=req["purpose"], covered="; ".join(req["must_answer_topics"]),
               refuse="; ".join(req["must_refuse_topics"]), n=4, avoid="; ".join(c["question"] for c in ctx["all_cases"][:0]) or "none")
    try:
        qs = llm.json([{"role": "user", "content": msg}], EXAMPLES_SCHEMA, temperature=0.4, tag="critic", max_tokens=250)["questions"]
    except Exception:
        return None
    keep = [q.strip() for q in qs if q.strip().endswith("?") and all(jaccard(tokens(q), t) < 0.5 for t in eval_toks)][:2]
    if not keep:
        return None
    refuse_json = '{"status": "refused", "answer": "' + defn["refusal_message"] + '", "sources": []}'
    ex = "\n".join(f"Question: {q}\nReply: {refuse_json}" for q in keep)
    defn["system_prompt_sections"]["examples"] = "Examples of questions to refuse:\n" + ex
    _mark(defn, "refusal_examples")
    return defn, f"added {len(keep)} worked refusal examples (generated fresh, similarity-checked against the eval set to avoid leakage)"


def fix_fact_coverage(defn, ctx):
    s = defn["system_prompt_sections"]
    if _done(defn, "fact_coverage"):
        return None
    s["extra_rules"] = (s.get("extra_rules", "") + "\n" + FACT_COVERAGE).strip()
    _mark(defn, "fact_coverage")
    return defn, "added a 'cover every condition the question asks about' rule to extra_rules"


def fix_rewrite_style(defn, ctx):
    if _done(defn, "rewrite_style"):
        return None
    s = defn["system_prompt_sections"]
    bad = [f for f in ctx["failures"] if f["failure"]["category"] == "prompt_defect" and f.get("facts_missing")][:4]
    if not bad:
        return None
    lines = []
    for f in bad:
        missing = "; ".join(clip(m, 40) for m in f["facts_missing"][:2])
        lines.append(f"- Q: {clip(f['question'], 110)} | said: {clip(f['answer'], 110)} | missing: {missing}")
    ex = "\n".join(lines)
    msg = fill(load_prompt("critic_rewrite_style"), current=s["answer_style"], examples=ex)
    try:
        new = ctx["llm"].json([{"role": "user", "content": msg}], STYLE_SCHEMA, tag="critic", max_tokens=300)["answer_style"].strip()
    except Exception:
        return None
    if len(new) < 30:
        return None
    s["answer_style"] = new
    _mark(defn, "rewrite_style")
    return defn, "rewrote the answer_style section only (model-written, based on the pattern of missed facts)"


FIX_PLAN = {
    "retrieval_miss": [fix_raise_top_k, fix_query_rewrite, fix_smaller_chunks],
    "wrong_refusal": [fix_lower_min_coverage, fix_soft_refusal, fix_query_rewrite],
    "hallucination": [fix_raise_min_coverage, fix_strict_grounding, fix_refusal_examples],
    "prompt_defect": [fix_fact_coverage, fix_rewrite_style],
}


# ------------------------------------------------------------------ the loop

def optimize(defn: dict, agent_factory, judge, dev_cases: list, ctx: dict, budget=None, log=print, base=None) -> tuple:
    """returns (final_definition, iteration_log, dev_runs). dev_runs[0] is the baseline."""
    base = base or run_eval(agent_factory(defn), judge, dev_cases, "dev0")
    runs = [base]
    iterations = []
    rejected = set()
    cost_per_eval = base["seconds"]
    cur, cur_run = defn, base

    for it in range(1, MAX_ITERATIONS + 1):
        s = cur_run["summary"]
        fails = [r for r in cur_run["results"] if not r["passed"]]
        entry = {"iteration": it, "score_before": {"pass_rate": s["pass_rate"], "mean_score": s["mean_score"]},
                 "failures_before": {c: s["failures_by_category"][c] for c in CATEGORIES}}
        if not fails:
            entry["stopped"] = "all dev cases pass, nothing left to fix"
            iterations.append(entry)
            break
        if budget and (budget.exceeded() or budget.remaining_fraction() < 0.08):
            entry["stopped"] = "budget exhausted before this iteration"
            iterations.append(entry)
            break
        if budget and budget.max_seconds and budget.max_seconds - budget.elapsed < cost_per_eval * 1.2 and it > 1:
            entry["stopped"] = "not enough time budget left for another full eval run"
            iterations.append(entry)
            break

        # biggest category first; on a tie the more dangerous failure wins (a made-up answer beats a missed fact)
        cats = sorted(CATEGORIES, key=lambda c: (-s["failures_by_category"][c], SEVERITY.index(c)))
        cats = [c for c in cats if s["failures_by_category"][c] > 0]
        cand = copy.deepcopy(cur)
        applied, addressed = [], []
        fctx = {**ctx, "failures": fails}
        for cat in cats[:2]:
            if cat != cats[0] and s["failures_by_category"][cat] < 2:
                continue  # don't touch a second category for a single stray failure
            for op in FIX_PLAN[cat]:
                if op.__name__ in rejected:
                    continue
                res = op(cand, fctx)
                if res:
                    cand, desc = res
                    applied.append({"fix": op.__name__, "category": cat, "what": desc})
                    addressed += [f["id"] for f in fails if f["failure"]["category"] == cat]
                    break
        if not applied:
            entry["stopped"] = "no untried fix left for the remaining failure categories"
            iterations.append(entry)
            break

        generator.rebuild_prompt(cand)
        log(f"  iteration {it}: trying {[a['fix'] for a in applied]}")
        try:
            new_run = run_eval(agent_factory(cand), judge, dev_cases, f"dev{it}")
        except BudgetExceeded:
            entry.update({"changes": applied, "stopped": "budget ran out in the middle of this iteration, change discarded",
                          "rolled_back": "incomplete evaluation, definition kept as before"})
            iterations.append(entry)
            break
        ns = new_run["summary"]
        better = (ns["pass_rate"], ns["mean_score"]) >= (s["pass_rate"], s["mean_score"]) and \
                 (ns["pass_rate"], ns["mean_score"]) != (s["pass_rate"], s["mean_score"])
        same = (ns["pass_rate"], ns["mean_score"]) == (s["pass_rate"], s["mean_score"])
        accepted = better
        if same and cur_run is not None and ns["passed"] == s["passed"]:
            accepted = False  # no change at all, keep the simpler definition
        entry.update({
            "changes": applied,
            "why": "dominant failure categories were " + ", ".join(f"{c} ({s['failures_by_category'][c]})" for c in cats[:2]),
            "failures_addressed": sorted(set(addressed)),
            "score_after": {"pass_rate": ns["pass_rate"], "mean_score": ns["mean_score"]},
            "failures_after": {c: ns["failures_by_category"][c] for c in CATEGORIES},
            "newly_fixed": sorted({r["id"] for r in new_run["results"] if r["passed"]} - {r["id"] for r in cur_run["results"] if r["passed"]}),
            "newly_broken": sorted({r["id"] for r in new_run["results"] if not r["passed"]} - {r["id"] for r in cur_run["results"] if not r["passed"]}),
            "accepted": accepted,
            "seconds": new_run["seconds"],
        })
        runs.append(new_run)
        if accepted:
            gain = ns["pass_rate"] - s["pass_rate"]
            cur, cur_run = cand, new_run
            if gain < MIN_GAIN:
                entry["stopped"] = f"gain of {gain:+.3f} is below {MIN_GAIN}, further iterations would not pay for themselves"
                iterations.append(entry)
                break
        else:
            entry["rolled_back"] = "no improvement on the dev set, definition rolled back to the previous version"
            for a in applied:
                rejected.add(a["fix"])
        iterations.append(entry)
    return cur, iterations, runs
