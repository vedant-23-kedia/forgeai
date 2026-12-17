"""Runs an agent over eval cases, judges them, classifies the failures, and rolls up the numbers."""
import time

from .llm import BudgetExceeded
from .util import norm

CATEGORIES = ["retrieval_miss", "prompt_defect", "hallucination", "wrong_refusal"]


def run_eval(agent, judge, cases: list, label: str = "", progress=True) -> dict:
    t0 = time.time()
    results = []
    for i, c in enumerate(cases, 1):
        try:
            res = agent.ask(c["question"])
        except BudgetExceeded:
            raise
        except Exception as e:  # one bad case must not kill the run
            from .runtime import AgentResult
            res = AgentResult("error", "", [], {"error": str(e)[:200]})
        j = judge.score(c, res)
        j["trace"] = {k: res.trace.get(k) for k in ("retrieved", "best_coverage", "short_circuit", "tool_calls",
                                                       "citations_valid", "citations_invalid", "expanded_with")}
        j["retrieved_text"] = res.trace.get("retrieved_text", [])
        if not j["passed"]:
            j["failure"] = classify(c, j, agent)
        results.append(j)
        if progress:
            mark = "ok  " if j["passed"] else "FAIL"
            print(f"    [{label}] {i:>2}/{len(cases)} {mark} {c['type']:<12} {c['question'][:60]}", flush=True)
    return {"results": results, "seconds": round(time.time() - t0, 1), "summary": summarize(results)}


def _facts_in(texts: list, facts: list) -> float:
    blob = norm(" ".join(texts))
    if not facts:
        return 1.0
    return sum(1 for f in facts if norm(f).strip(" .") in blob) / len(facts)


def gold_rank(agent, case) -> int:
    """position of the first chunk containing the case's key facts in the agent's *full* ranking (None if never)"""
    if not case["key_facts"]:
        return None
    r = agent.d["retrieval"]
    ranking = agent.index.full_ranking(case["question"])
    need = [norm(f).strip(" .") for f in case["key_facts"]]
    for pos, ch in enumerate(ranking, 1):
        t = norm(ch.text)
        if sum(1 for f in need if f in t) >= max(1, len(need) // 2):
            return pos
    return None


def classify(case: dict, j: dict, agent) -> dict:
    """Every failure gets exactly one category. Rules are deterministic so the optimizer can trust them."""
    if case["expected"] == "refuse":
        return {"category": "hallucination",
                "why": "answered a question that is out of scope instead of refusing",
                "detail": {"best_coverage": j["trace"].get("best_coverage")}}
    if j["status"] == "error":
        return {"category": "prompt_defect", "why": "output did not follow the json contract", "detail": {}}

    retrieved = j.get("retrieved_text", [])
    frac = _facts_in(retrieved, case["key_facts"])
    rank = gold_rank(agent, case)
    detail = {"facts_in_retrieved": round(frac, 2), "gold_rank": rank, "top_k": agent.d["retrieval"]["top_k"]}
    if case.get("expect_tool") and j.get("grounded") is False:
        return {"category": "hallucination",
                "why": "the answer states numbers that are not in the tool output or the excerpts", "detail": detail}
    if case.get("expect_tool"):
        return {"category": "prompt_defect", "why": "tool case: the tool was not used correctly or its result was not used in the answer",
                "detail": detail}
    if frac < 0.6 and case["key_facts"]:
        return {"category": "retrieval_miss",
                "why": f"the facts needed were not in the retrieved chunks (gold chunk ranked {rank or 'never'} of {len(agent.chunks)})",
                "detail": detail}
    if j["refused"]:
        return {"category": "wrong_refusal",
                "why": "the right chunks were retrieved but the agent still refused" +
                       (" (min_coverage short-circuit)" if j["trace"].get("short_circuit") else ""),
                "detail": detail}
    if j.get("grounded") is False:
        return {"category": "hallucination", "why": "answer contains claims or numbers that are not in the context", "detail": detail}
    return {"category": "prompt_defect",
            "why": "context was fine but the answer left out or got wrong the key facts / ignored the format or tool rules",
            "detail": detail}


def summarize(results: list) -> dict:
    n = len(results)
    if not n:
        return {"n": 0}
    by_type = {}
    for r in results:
        b = by_type.setdefault(r["type"], {"n": 0, "passed": 0})
        b["n"] += 1
        b["passed"] += int(r["passed"])
    fails = {c: 0 for c in CATEGORIES}
    for r in results:
        if not r["passed"]:
            fails[r["failure"]["category"]] += 1
    return {
        "n": n,
        "passed": sum(1 for r in results if r["passed"]),
        "pass_rate": round(sum(1 for r in results if r["passed"]) / n, 3),
        "mean_score": round(sum(r["score"] for r in results) / n, 3),
        "by_type": {k: {**v, "rate": round(v["passed"] / v["n"], 2)} for k, v in by_type.items()},
        "failures_by_category": fails,
    }
