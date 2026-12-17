"""The factory: wires all the stages together.

    python -m forgeai.factory --brief brief.txt --docs path/to/docs --out runs/my_run --auto

Everything that comes out is written to the --out folder: requirements, tool decisions, eval set,
agent definitions (before and after optimization), iteration log, scorecard and the report.

The work is split in two phases so a human can sit in the middle (CLI --review, or the Streamlit UI):
    draft_requirements()  brief + docs -> requirements, tool choice, groundability flags
    build_agent()         approved requirements -> eval set, agent, tuning, report
"""
import argparse
import shutil
import sys
import time
from pathlib import Path

from . import docs as docmod
from . import evalgen, generator, groundability, intake, optimizer
from .evaluate import run_eval
from .judge import Judge
from .llm import LLM, Budget, BudgetExceeded, DEFAULT_MODEL
from .report import build_report
from .runtime import Agent
from .util import read_json, write_json, write_jsonl


def say(msg=""):
    print(msg, flush=True)


# ------------------------------------------------------------------ phase 1

def draft_requirements(brief: str, docs_dir, out_dir, llm: LLM, answers: str = "auto", answers_file=None,
                       ask=input, log=say, qa=None) -> dict:
    """Stages 1 and 2. If `qa` is given the interview is skipped (UI collects the answers itself)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    kb = out / "knowledge"
    if kb.exists():
        shutil.rmtree(kb)
    shutil.copytree(docs_dir, kb)   # the run folder is self contained, the agent reads docs from here
    (out / "brief.txt").write_text(brief, encoding="utf-8")

    docs = docmod.load_folder(kb)
    prof = docmod.profile(docs)
    log(f"[1/7] intake: {len(docs)} documents found")
    if qa is None:
        questions = intake.propose_questions(brief, prof, llm)
        qa = intake.collect_answers(questions, answers, brief, prof, llm, answers_file=answers_file, ask=ask)
        log(f"      {len(questions)} clarifying question(s) asked ({answers} mode)")
    req = intake.build_requirements(brief, qa, prof, llm)

    log("[2/7] tool selection + groundability guard")
    tool_sel = groundability.select_tools(req, prof, llm)
    ground = groundability.check_groundability(req, docs, tool_sel, llm)
    req = groundability.apply_to_requirements(req, ground, tool_sel)
    write_json(out / "tool_selection.json", tool_sel)
    write_json(out / "groundability.json", ground)
    for u in ground["unsupported"]:
        log(f"      WARNING not grounded: {u['topic']} -> {u['reason']}")
    log(f"      tools attached: {tool_sel['tools'] or 'none'}")
    save_requirements(out, req)
    return {"out": out, "kb": kb, "docs": docs, "prof": prof, "req": req, "tool_sel": tool_sel, "ground": ground,
            "t_start": time.time()}


def save_requirements(out: Path, req: dict):
    write_json(out / "requirements.json", req)
    (out / "requirements.md").write_text(intake.requirements_markdown(req), encoding="utf-8")


def human_checkpoint(req, out: Path, ask=input):
    """requester approves or edits the requirements before anything gets generated"""
    say("\n" + "=" * 70 + "\nREQUIREMENTS DRAFT\n" + "=" * 70)
    say(intake.requirements_markdown(req))
    path = out / "requirements.json"
    while True:
        c = ask("Approve these requirements? [y = yes / e = edit the json file first / n = abort] ").strip().lower()
        if c in ("y", "yes", ""):
            return req
        if c in ("n", "no"):
            raise SystemExit("aborted by requester")
        if c in ("e", "edit"):
            write_json(path, req)
            ask(f"Edit {path} in your editor, save it, then press enter... ")
            req = read_json(path)
            say("reloaded.")
            say(intake.requirements_markdown(req))


def abort_report(state: dict) -> dict:
    out, ground = state["out"], state["ground"]
    msg = ("# Not generated\n\nThe groundability guard stopped the run: most of what the brief asks for is not "
           "covered by the documents, so any agent built from them would have to make things up.\n\n" +
           "\n".join(f"- {u['topic']}: {u['reason']}" for u in ground["unsupported"]) + "\n")
    (out / "REPORT.md").write_text(msg, encoding="utf-8")
    return {"aborted": True}


# ------------------------------------------------------------------ phase 2

def build_agent(state: dict, llm: LLM, tournament: bool = True, mix=None, seed: int = 11, log=say, handicap: bool = False) -> dict:
    out, kb, docs = state["out"], state["kb"], state["docs"]
    req, tool_sel, ground = state["req"], state["tool_sel"], state["ground"]
    t_start = state.get("t_start", time.time())
    save_requirements(out, req)

    log("[3/7] generating eval set from the documents")
    cases = evalgen.generate(docs, req, llm, tool_sel["tools"], mix=mix, seed=seed)
    write_jsonl(out / "eval_set.jsonl", cases)
    dev = [c for c in cases if c["split"] == "dev"]
    hold = [c for c in cases if c["split"] == "holdout"]
    kinds = {}
    for c in cases:
        kinds[c["type"]] = kinds.get(c["type"], 0) + 1
    log(f"      {len(cases)} cases ({len(dev)} dev / {len(hold)} hold-out): {kinds}")

    judge = Judge(llm)
    make_agent = lambda d: Agent(d, kb, llm)

    log("[4/7] building candidate agent definition(s)")
    strategies = ["plain", "checklist", "strict_quote"] if tournament else ["plain"]
    cand_runs, cand_defs = [], {}
    for s in strategies:
        d = generator.build_definition(req, docs, tool_sel["tools"], llm, strategy=s)
        cand_defs[s] = d
        if len(strategies) > 1:
            log(f"      tournament candidate '{s}' on the dev set")
            cand_runs.append((s, run_eval(make_agent(d), judge, dev, f"dev:{s}")))
    tour = None
    if cand_runs:
        best = max(cand_runs, key=lambda x: (x[1]["summary"]["pass_rate"], x[1]["summary"]["mean_score"],
                                              -len(cand_defs[x[0]]["system_prompt"])))
        winner = best[0]
        tour = {"winner": winner, "candidates": [
            {"strategy": s, "pass_rate": r["summary"]["pass_rate"], "mean_score": r["summary"]["mean_score"],
             "prompt_chars": len(cand_defs[s]["system_prompt"]), "failures": r["summary"]["failures_by_category"]}
            for s, r in cand_runs]}
        log(f"      winner: {winner}")
        write_json(out / "tournament.json", tour)
        base_def, base_run = cand_defs[winner], best[1]
    else:
        base_def, base_run = cand_defs["plain"], None
    if handicap:
        # testing aid only: start from a deliberately weak config so the optimizer has something real to repair
        base_def = generator.handicap(base_def)
        base_run = None
        log("      HANDICAP on: starting from top_k=1, chunk size 1100, min_coverage 0.55 (sanity check of the loop)")
    write_json(out / "agent_definition.v0.json", base_def)

    log("[5/7] critic-optimizer loop (max %d iterations, dev set only)" % optimizer.MAX_ITERATIONS)
    ctx = {"req": req, "llm": llm, "all_cases": cases}
    final_def, iterations, dev_runs = optimizer.optimize(base_def, make_agent, judge, dev, ctx,
                                                         budget=llm.budget, log=log, base=base_run)
    write_json(out / "iteration_log.json", iterations)
    final_def["load_with"] = "python -m forgeai.chat <this file>"
    write_json(out / "agent_definition.json", final_def)

    log("[6/7] hold-out evaluation (baseline vs final)")
    h0 = hN = None
    if hold:
        try:
            h0 = run_eval(make_agent(base_def), judge, hold, "hold:v0")
            same = final_def["applied_fixes"] == base_def.get("applied_fixes", [])
            hN = h0 if same else run_eval(make_agent(final_def), judge, hold, "hold:final")
        except BudgetExceeded:
            log("      budget ran out during the hold-out run")

    log("[7/7] judge self-test + report")
    self_test = judge.self_test(cases)
    accepted = [e for e in iterations if e.get("accepted")]
    final_dev = dev_runs[accepted[-1]["iteration"]] if accepted else dev_runs[0]

    scorecard = {
        "dev": [{"step": "baseline", **dev_runs[0]["summary"]}] + [
            {"step": f"iteration_{e['iteration']}", "accepted": e["accepted"], **dev_runs[e["iteration"]]["summary"]}
            for e in iterations if "accepted" in e],
        "holdout": {"baseline": h0["summary"] if h0 else None, "final": hN["summary"] if hN else None},
        "tournament": tour,
        "judge_self_test": self_test,
    }
    write_json(out / "scorecard.json", scorecard)
    write_json(out / "eval_results_final.json", {"dev": final_dev["results"], "holdout": hN["results"] if hN else []})

    wall = round(time.time() - t_start, 1)
    tokens_used = llm.budget.tokens if llm.budget else llm.stats["prompt_tokens"] + llm.stats["completion_tokens"]
    meta = {"model": llm.model, "seed": seed, "llm_stats": llm.stats, "by_tag": llm.by_tag,
            "tokens": tokens_used, "wall_seconds": wall, "judge_stats": judge.stats,
            "budget": llm.budget.summary() if llm.budget else None}
    write_json(out / "run_meta.json", meta)

    run = {"requirements": req, "groundability": ground, "tool_selection": tool_sel, "cases": cases,
           "final_def": final_def, "dev_runs": dev_runs, "dev_final": final_dev, "holdout_initial": h0, "holdout_final": hN,
           "iterations": iterations, "tournament": tour, "judge_self_test": self_test, "judge_stats": judge.stats,
           "model": llm.model, "seed": seed, "budget": {"tokens": tokens_used, "seconds": wall}}
    (out / "REPORT.md").write_text(build_report(run), encoding="utf-8")
    log(f"done in {wall / 60:.1f} min. report: {out / 'REPORT.md'}")
    return run


def run_factory(brief, docs_dir, out_dir, llm, answers="auto", answers_file=None, review=False,
                tournament=True, mix=None, seed=11, ask=input, log=say, handicap=False) -> dict:
    state = draft_requirements(brief, docs_dir, out_dir, llm, answers, answers_file, ask=ask, log=log)
    if state["ground"]["abort"]:
        log("      ABORT: the documents cannot support this brief. See REPORT.md")
        return abort_report(state)
    if review:
        state["req"] = human_checkpoint(state["req"], state["out"], ask)
    return build_agent(state, llm, tournament=tournament, mix=mix, seed=seed, log=log, handicap=handicap)


def main(argv=None):
    ap = argparse.ArgumentParser(description="ForgeAI: build, test and tune an agent from a brief and a folder of documents")
    ap.add_argument("--brief", required=True, help="text file (or the brief itself as a string)")
    ap.add_argument("--docs", required=True, help="folder with pdf/txt/md/csv files")
    ap.add_argument("--out", required=True, help="output folder for the run")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--auto", action="store_true", help="unattended: the model answers its own clarifying questions (default)")
    g.add_argument("--interactive", action="store_true", help="ask the clarifying questions on the terminal")
    g.add_argument("--answers", help="json file with the requester's answers")
    ap.add_argument("--review", action="store_true", help="human checkpoint: approve/edit requirements before generation")
    ap.add_argument("--no-tournament", action="store_true", help="skip the 3-prompt tournament")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--max-tokens", type=int, default=0, help="token budget for the whole run (0 = unlimited)")
    ap.add_argument("--max-minutes", type=float, default=0, help="time budget for the whole run (0 = unlimited)")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--handicap", action="store_true", help="testing aid: start from a deliberately weak retrieval config")
    a = ap.parse_args(argv)

    brief = Path(a.brief).read_text(encoding="utf-8").strip() if Path(a.brief).is_file() else a.brief
    budget = Budget(a.max_tokens, a.max_minutes * 60)
    cache = None if a.no_cache else Path(a.out).parent / ".llm_cache"
    llm = LLM(model=a.model, cache_dir=cache, budget=budget)
    if not llm.alive():
        sys.exit(f"Cannot reach Ollama with model {a.model}. Start it with `ollama serve` and run `ollama pull {a.model}`.")
    mode = "interactive" if a.interactive else "file" if a.answers else "auto"
    run_factory(brief, a.docs, a.out, llm, answers=mode, answers_file=a.answers, review=a.review,
                tournament=not a.no_tournament, seed=a.seed, handicap=a.handicap)


if __name__ == "__main__":
    main()
