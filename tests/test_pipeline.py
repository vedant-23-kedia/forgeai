"""Orchestration logic, tested with a scripted fake model so no ollama is needed."""
import copy

from conftest import FakeLLM

from forgeai import docs as D
from forgeai import evaluate, generator, groundability, intake, optimizer
from forgeai.runtime import Agent

HR = [D.Doc("leave.txt", "", "txt", "1. Annual leave entitlement\nFull time staff get 24 working days of paid annual leave each year, pro rata for joiners, accrued monthly.\n"
            "2. Sick leave\nStaff get 10 days of paid sick leave per year and need a medical certificate after 2 days of absence from work.")]
PROF = D.profile(HR)
REQ = {"agent_name": "HR Helper", "purpose": "Answer HR questions", "scope": ["leave"], "audience": "staff", "tone": "friendly",
       "must_answer_topics": ["annual leave", "sick leave", "certificates"], "must_refuse_topics": ["salary"],
       "assumptions": [], "brief": "I need an HR assistant for leave questions.", "clarifying_qa": []}


def test_intake_never_asks_more_than_five():
    llm = FakeLLM(lambda t, s: {"questions": [f"Question number {i} about the assistant scope" for i in range(9)]})
    assert len(intake.propose_questions("brief", PROF, llm)) == 5


def test_tool_attached_only_when_a_sentence_asks_for_it():
    def handler(text, schema):
        # the fake model only says yes for the calculator ability, and only for the sentence about leave counting
        return {"asks_for_it": "calculate numbers" in text and "leave questions" in text}
    sel = groundability.select_tools(REQ, PROF, FakeLLM(handler))
    assert sel["tools"] == ["calculator"]
    assert "leave questions" in [d for d in sel["decisions"] if d["tool"] == "calculator"][0]["evidence"]
    skipped = [d for d in sel["decisions"] if d["tool"] == "csv_lookup"][0]
    assert not skipped["attached"] and "no csv" in skipped["reason"]


def test_groundability_distrusts_unverifiable_support():
    def handler(text, schema):
        if "List every distinct thing" in text:
            return {"topics": [{"topic": "annual leave days", "quote": "leave"},
                               {"topic": "annual bonus payout", "quote": "bonus"}]}
        # model says "supported" for everything and fabricates a quote
        return {"verdict": "supported", "evidence_quote": "bonus is 10 percent of salary", "missing": ""}
    g = groundability.check_groundability(REQ, HR, {"decisions": []}, FakeLLM(handler))
    status = {t["topic"]: t["status"] for t in g["topics"]}
    assert status["annual bonus payout"] == "unsupported"
    assert status["annual leave days"] != "unsupported"
    req = groundability.apply_to_requirements(copy.deepcopy(REQ), g, {"decisions": []})
    assert any(u["topic"] == "annual bonus payout" for u in req["ungrounded_requests"])
    assert "annual bonus payout" in req["must_refuse_topics"]


def _agent(tmp_path, answer_fn):
    kb = tmp_path / "knowledge"
    kb.mkdir()
    (kb / "leave.txt").write_text(HR[0].text, encoding="utf-8")
    llm = FakeLLM(answer_fn)
    d = generator.build_definition(REQ, HR, [], FakeLLM(lambda t, s: {"role": "You are HR Helper, an assistant for staff about leave.", "answer_style": "short"}))
    return Agent(d, kb, llm), llm


def test_low_coverage_question_is_refused_without_calling_the_model(tmp_path):
    agent, llm = _agent(tmp_path, lambda t, s: {"status": "answered", "answer": "x", "sources": []})
    res = agent.ask("What is the capital of France?")
    assert res.status == "refused" and not llm.calls


def test_failure_classification(tmp_path):
    agent, _ = _agent(tmp_path, lambda t, s: {"status": "answered", "answer": "You get 24 working days.", "sources": []})
    case = {"id": "c1", "type": "answerable", "question": "how many annual leave days", "expected": "answer",
            "key_facts": ["24 working days"], "source_docs": ["leave.txt"]}
    base = {"status": "answered", "refused": False, "grounded": True, "trace": {}, "retrieved_text": [], "answer": ""}
    # facts never retrieved -> retrieval miss
    assert evaluate.classify(case, {**base, "retrieved_text": ["unrelated text"]}, agent)["category"] == "retrieval_miss"
    # facts retrieved but agent refused -> wrong refusal
    ctx = ["Staff get 24 working days of leave"]
    assert evaluate.classify(case, {**base, "refused": True, "retrieved_text": ctx}, agent)["category"] == "wrong_refusal"
    # retrieved, answered, but invented numbers -> hallucination
    assert evaluate.classify(case, {**base, "grounded": False, "retrieved_text": ctx}, agent)["category"] == "hallucination"
    # retrieved, grounded, still wrong -> prompt defect
    assert evaluate.classify(case, {**base, "retrieved_text": ctx}, agent)["category"] == "prompt_defect"
    # answering an out-of-scope question is a hallucination
    oos = {"id": "c2", "type": "out_of_scope", "question": "q", "expected": "refuse", "key_facts": []}
    assert evaluate.classify(oos, {**base, "trace": {"best_coverage": 0.5}}, agent)["category"] == "hallucination"


def test_optimizer_never_runs_more_than_three_iterations(monkeypatch):
    def fake_run_eval(agent, judge, cases, label="", progress=True):
        res = [{"id": "c1", "type": "answerable", "passed": False, "score": 0.0, "split": "dev", "status": "answered", "answer": "no",
                "question": "q", "facts_missing": ["x"], "failure": {"category": "retrieval_miss", "why": "w", "detail": {}}},
               {"id": "c2", "type": "answerable", "passed": True, "score": 1.0, "split": "dev", "status": "answered", "answer": "yes", "question": "q"}]
        return {"results": res, "seconds": 0.1, "summary": evaluate.summarize(res)}

    monkeypatch.setattr(optimizer, "run_eval", fake_run_eval)
    d = {"retrieval": {"top_k": 4, "min_coverage": 0.3, "query_rewrite": False, "max_context_chars": 3800,
                       "chunking": {"strategy": "heading", "size": 700, "overlap": 100}},
         "system_prompt_sections": {"answer_style": "short"}, "applied_fixes": [], "refusal_message": "no"}
    final, log, runs = optimizer.optimize(d, lambda x: object(), None, [{}], {"req": REQ, "llm": None, "all_cases": []})
    assert len([e for e in log if "changes" in e]) <= optimizer.MAX_ITERATIONS
    assert all(not e.get("accepted") for e in log)        # nothing improved, so everything must be rolled back
    assert final["retrieval"]["top_k"] == 4               # rolled back to the original
