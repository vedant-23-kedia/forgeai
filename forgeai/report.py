"""Stage 7: honest report. Everything in here is computed from the run artifacts, nothing is written by the model."""
from .evaluate import CATEGORIES
from .util import clip

EXPLAIN = {
    "retrieval_miss": "BM25 is a keyword matcher. When the user's wording differs from the document's wording the right chunk can rank below top_k, or never show up.",
    "wrong_refusal": "The agent had what it needed but still declined. Usually the coverage gate is too tight for loosely worded questions, or the refusal rules are too eager.",
    "hallucination": "The agent answered something the documents do not support (or answered an out-of-scope question). A 3B model fills gaps with plausible text unless the retrieval gate stops it earlier.",
    "prompt_defect": "The right context was in front of the model and it still missed or garbled the specific facts. This is the model's own limit more than a configuration problem.",
}


def _pct(x):
    return f"{x * 100:.0f}%"


def wilson(k: int, n: int, z: float = 1.96):
    """95% interval for a pass rate. With 10-15 cases it is wide, which is the point of printing it."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return (max(0.0, c - h), min(1.0, c + h))


def verdict(holdout_final: dict, final_dev: dict, self_test: dict) -> str:
    h = holdout_final["summary"] if holdout_final else None
    use = h if h and h["n"] else final_dev["summary"]
    rate, n = use["pass_rate"], use["n"]
    halluc = use["failures_by_category"]["hallucination"]
    notes = []
    acc = (self_test or {}).get("overall_accuracy")
    if acc is not None and acc < 0.85:
        notes.append(f"The judge only got {_pct(acc)} of its own control checks right, so treat every number here as unreliable.")
    if n < 15:
        notes.append(f"Only {n} cases behind this number, which is too few to call it either way.")
    if rate >= 0.85 and halluc == 0 and not notes:
        head = "Looks ready for supervised use. Keep a human in the loop and re-run the evals when the documents change."
    elif rate >= 0.65 and halluc == 0:
        head = "Usable with caution. It gets most things right but the failures below are real, so do not leave it unattended on anything that matters."
    elif rate >= 0.65:
        head = "Usable with caution, and it does hallucinate on some cases, which is the failure that matters most. Not for unattended use."
    else:
        head = "Not ready. Too many failures on cases it should handle. Treat it as a draft that needs more work on the documents, the retrieval setup or a bigger model."
    return " ".join([head] + notes)


def build_report(run: dict) -> str:
    req, ground, tools = run["requirements"], run["groundability"], run["tool_selection"]
    cases, final = run["cases"], run["final_def"]
    dev0, devN = run["dev_runs"][0], run["dev_final"]
    h0, hN = run.get("holdout_initial"), run.get("holdout_final")
    L = []
    a = L.append
    a(f"# Quality report: {req['agent_name']}")
    a("")
    a(f"Brief: _{req['brief']}_")
    a("")
    a(f"Model: `{run['model']}` (agent, generator and judge). Tokens used: {run['budget']['tokens']:,}. "
      f"Wall clock: {run['budget']['seconds'] / 60:.1f} min. Eval seed {run['seed']}.")
    a("")
    a("## Bottom line")
    a("")
    cur = hN or devN
    lo, hi = wilson(cur["summary"]["passed"], cur["summary"]["n"])
    a(f"Final pass rate on the **hold-out** cases (never used to tune anything): **{_pct(cur['summary']['pass_rate'])}** "
      f"({cur['summary']['passed']}/{cur['summary']['n']}), 95% interval {_pct(lo)} to {_pct(hi)}." if hN else
      f"Final pass rate on dev cases: **{_pct(devN['summary']['pass_rate'])}**. No hold-out run.")
    a(f"Dev pass rate went from {_pct(dev0['summary']['pass_rate'])} to {_pct(devN['summary']['pass_rate'])} "
      f"over {len(run['iterations'])} optimizer iteration(s). The dev number is optimistic, because the optimizer looked at those cases.")
    a("")
    a(verdict(hN, devN, run['judge_self_test']))
    a("")

    a("## Scorecard")
    a("")
    a("| step | set | cases | pass rate | mean score | retrieval | prompt | halluc. | wrong refusal |")
    a("|---|---|---|---|---|---|---|---|---|")
    def row(label, split, r):
        s = r["summary"]
        f = s["failures_by_category"]
        a(f"| {label} | {split} | {s['n']} | {_pct(s['pass_rate'])} | {s['mean_score']:.2f} | {f['retrieval_miss']} | "
          f"{f['prompt_defect']} | {f['hallucination']} | {f['wrong_refusal']} |")
    row("baseline", "dev", dev0)
    cur_run = dev0
    for it in run["iterations"]:
        if "score_after" not in it:
            continue
        idx = it["iteration"]
        r = run["dev_runs"][idx] if idx < len(run["dev_runs"]) else None
        if r:
            row(f"iteration {idx}" + ("" if it["accepted"] else " (rolled back)"), "dev", r)
    if h0:
        row("baseline", "hold-out", h0)
    if hN:
        row("final", "hold-out", hN)
    a("")
    a("Score by case type on the final definition:")
    a("")
    a("| type | dev | hold-out |")
    a("|---|---|---|")
    types = sorted({c["type"] for c in cases})
    for t in types:
        d = devN["summary"]["by_type"].get(t)
        h = hN["summary"]["by_type"].get(t) if hN else None
        dtxt = f"{d['passed']}/{d['n']}" if d else "-"
        htxt = f"{h['passed']}/{h['n']}" if h else "-"
        a(f"| {t} | {dtxt} | {htxt} |")
    a("")

    a("## What happened in each iteration")
    a("")
    for it in run["iterations"]:
        a(f"**Iteration {it['iteration']}**: dev {_pct(it['score_before']['pass_rate'])} before"
          + (f", {_pct(it['score_after']['pass_rate'])} after." if "score_after" in it else "."))
        for ch in it.get("changes", []):
            a(f"- `{ch['fix']}` for {ch['category'].replace('_', ' ')}: {ch['what']}")
        if "accepted" in it:
            a(f"- fixed: {', '.join(it['newly_fixed']) or 'none'}; broke: {', '.join(it['newly_broken']) or 'none'}; "
              f"{'**kept**' if it['accepted'] else '**rolled back**'}")
        if it.get("stopped"):
            a(f"- stopped: {it['stopped']}")
        a("")

    if run.get("tournament"):
        a("## Prompt tournament")
        a("")
        a("| candidate | dev pass rate | mean score | prompt chars |")
        a("|---|---|---|---|")
        for t in run["tournament"]["candidates"]:
            a(f"| {t['strategy']}{' (winner)' if t['strategy'] == run['tournament']['winner'] else ''} | "
              f"{_pct(t['pass_rate'])} | {t['mean_score']:.2f} | {t['prompt_chars']} |")
        a("")

    a("## What still fails and why")
    a("")
    final_fails = [r for r in devN["results"] if not r["passed"]] + ([r for r in hN["results"] if not r["passed"]] if hN else [])
    if not final_fails:
        a("Nothing failed on the final run. That is suspicious on a set this small, so read the limitations below before trusting it.")
        a("")
    else:
        by_cat = {}
        for r in final_fails:
            by_cat.setdefault(r["failure"]["category"], []).append(r)
        for cat in CATEGORIES:
            rs = by_cat.get(cat)
            if not rs:
                continue
            a(f"### {cat.replace('_', ' ')} ({len(rs)})")
            a("")
            a(EXPLAIN[cat])
            a("")
            for r in rs:
                a(f"- [{r['split']}] _{r['question']}_  ")
                a(f"  got `{r['status']}`: {clip(r['answer'], 140) or '(empty)'}  ")
                a(f"  why it failed: {r['failure']['why']}; {'; '.join(r['reasons'])}")
            a("")

    a("## Groundability guard")
    a("")
    if ground["unsupported"] or ground["partial"]:
        for u in ground["unsupported"]:
            a(f"- **Not supported by the documents:** {u['topic']} ({u['reason']}). Agent was told to refuse it.")
        for u in ground["partial"]:
            a(f"- **Only partly supported:** {u['topic']} ({u['reason']}).")
    else:
        a("Every requested topic was backed by the documents.")
    a("")

    a("## Tools")
    a("")
    for d in tools["decisions"]:
        a(f"- {d['tool']}: {'**attached**' if d['attached'] else 'not attached'} - {clip(d['reason'], 150)}")
    a("")

    a("## How far to trust the judge")
    a("")
    st = run["judge_self_test"]
    if st.get("n_checks"):
        a(f"Before trusting the scores I fed the judge answers whose correct verdict I already knew: overall it got "
          f"{_pct(st['overall_accuracy'])} of {st['n_checks']} checks right.")
        a("")
        for k, v in st["controls"].items():
            if v["n"]:
                a(f"- {k}: {v['correct']}/{v['n']}")
        a("")
    js = run["judge_stats"]
    a(f"The LLM was consulted for borderline fact matches {js['llm_fact_calls']} times and changed the verdict {js['llm_upgrades']} times; "
      f"borderline groundedness checks: {js['llm_ground_calls']}.")
    a("")

    a("## Limitations you should know about")
    a("")
    a(f"- The eval set has {len(cases)} cases ({sum(1 for c in cases if c['split'] == 'holdout')} hold-out). One case moves the pass rate by several points, so small differences are noise.")
    a(f"- The test questions were written by the same small model that is being tested, then filtered by code. Lexical filters catch a lot but not everything, and a model tends to write questions it can answer.")
    a(f"- Agent and judge are both `{run['model']}`. The judge mostly runs deterministic checks, but any LLM-judged borderline case could be biased towards its own phrasing.")
    a("- Groundedness is measured by word and number overlap with the retrieved text. It catches invented numbers well and subtle misreadings poorly.")
    a("- Retrieval is BM25 only. There are no embeddings, so synonyms are handled only through the optional query-expansion step.")
    a("")
    return "\n".join(L) + "\n"
