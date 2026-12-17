"""Stage 1: intake interviewer.

brief + document overview -> (at most 5) clarifying questions -> answers -> requirements document.

Answers can come from three places so the factory can also run unattended:
  interactive : asks on the terminal
  file        : a json file {"question text": "answer"} or a plain list of answers
  auto        : the model answers its own questions from the docs, and flags the guesses as assumptions
"""
from . import docs as docmod
from .util import clip, fill, load_prompt, read_json, tokens

MAX_QUESTIONS = 5

QUESTIONS_SCHEMA = {
    "type": "object",
    "properties": {"questions": {"type": "array", "items": {"type": "string"}}},
    "required": ["questions"],
}
ANSWER_SCHEMA = {
    "type": "object",
    "properties": {"answer": {"type": "string"}, "basis": {"type": "string", "enum": ["brief_or_documents", "assumption"]}},
    "required": ["answer", "basis"],
}
REQ_SCHEMA = {
    "type": "object",
    "properties": {
        "agent_name": {"type": "string"},
        "purpose": {"type": "string"},
        "scope": {"type": "array", "items": {"type": "string"}},
        "audience": {"type": "string"},
        "tone": {"type": "string"},
        "must_answer_topics": {"type": "array", "items": {"type": "string"}},
        "must_refuse_topics": {"type": "array", "items": {"type": "string"}},
        "assumptions": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["agent_name", "purpose", "scope", "audience", "tone", "must_answer_topics",
                 "must_refuse_topics", "assumptions"],
}


def propose_questions(brief: str, prof: dict, llm) -> list:
    msg = fill(load_prompt("intake_questions"), brief=brief, profile=docmod.profile_text(prof), max_q=MAX_QUESTIONS)
    out = llm.json([{"role": "user", "content": msg}], QUESTIONS_SCHEMA, tag="intake")
    seen, qs = set(), []
    for q in out.get("questions", []):
        q = " ".join(str(q).split())
        if len(q) < 8 or q.lower() in seen:
            continue
        seen.add(q.lower())
        qs.append(q if q.endswith("?") else q + "?")
    return qs[:MAX_QUESTIONS]  # hard cap, whatever the model decides to do


def collect_answers(questions: list, mode: str, brief: str, prof: dict, llm, answers_file=None, ask=input) -> list:
    qa = []
    if mode == "file":
        raw = read_json(answers_file)
        for i, q in enumerate(questions):
            if isinstance(raw, dict):
                a = raw.get(q) or list(raw.values())[i] if i < len(raw) else ""
            else:
                a = raw[i] if i < len(raw) else ""
            qa.append({"question": q, "answer": a or "No preference.", "basis": "requester"})
    elif mode == "interactive":
        print("\nA few questions before I start (press enter to skip one):\n")
        for q in questions:
            a = ask(f"  {q}\n  > ").strip()
            qa.append({"question": q, "answer": a or "No preference.", "basis": "requester" if a else "assumption"})
    else:  # auto
        for q in questions:
            msg = fill(load_prompt("intake_auto_answer"), brief=brief, profile=docmod.profile_text(prof), question=q)
            r = llm.json([{"role": "user", "content": msg}], ANSWER_SCHEMA, tag="intake")
            qa.append({"question": q, "answer": r["answer"].strip(), "basis": r["basis"]})
    return qa


def build_requirements(brief: str, qa: list, prof: dict, llm) -> dict:
    qa_text = "\n".join(f"Q: {x['question']}\nA: {x['answer']}" for x in qa) or "(no questions were asked)"
    msg = fill(load_prompt("intake_requirements"), brief=brief, qa=qa_text, profile=docmod.profile_text(prof))
    req = llm.json([{"role": "user", "content": msg}], REQ_SCHEMA, tag="intake", max_tokens=900)

    # the model sometimes returns empty lists or one giant string, clean that up
    for key in ("scope", "must_answer_topics", "must_refuse_topics", "assumptions"):
        req[key] = [" ".join(str(x).split()) for x in req.get(key, []) if str(x).strip()][:8]
    if len(req["must_answer_topics"]) < 3:
        # fall back to headings from the docs so we never ship an empty requirements doc
        heads = [h for it in prof["docs"] for h in it.get("headings", [])]
        for h in heads:
            if h not in req["must_answer_topics"]:
                req["must_answer_topics"].append(h)
            if len(req["must_answer_topics"]) >= 4:
                break
        req["assumptions"].append("must_answer_topics were topped up from document headings because the brief gave too few")
    # the model sometimes pastes the requester's whole answer into the refuse list. A refuse item that is very long,
    # or that swallows one of the must-answer topics inside a long compound sentence, is that mistake, drop it.
    answer_sets = [set(tokens(t)) for t in req["must_answer_topics"] if tokens(t)]
    def _bad_refuse(item):
        toks = set(tokens(item))
        return len(item) > 100 or (len(toks) >= 8 and any(a <= toks for a in answer_sets))
    dropped = [x for x in req["must_refuse_topics"] if _bad_refuse(x)]
    req["must_refuse_topics"] = [x for x in req["must_refuse_topics"] if not _bad_refuse(x)]
    if dropped:
        req["assumptions"].append("dropped malformed must-refuse entries written by the model: " + "; ".join(d[:60] for d in dropped))
    if not req["must_refuse_topics"]:
        req["must_refuse_topics"] = ["anything not covered by the provided documents"]
    req["brief"] = brief
    req["clarifying_qa"] = qa
    req["ungrounded_requests"] = []
    req["tool_needs"] = []
    return req


def requirements_markdown(req: dict) -> str:
    def bl(items):
        return "\n".join(f"- {i}" for i in items) or "- (none)"
    lines = [
        f"# Requirements: {req['agent_name']}", "",
        f"**Brief:** {req['brief']}", "",
        f"**Purpose:** {req['purpose']}", "",
        "## Scope", bl(req["scope"]), "",
        f"## Audience\n{req['audience']}", "",
        f"## Tone\n{req['tone']}", "",
        "## Must answer", bl(req["must_answer_topics"]), "",
        "## Must refuse", bl(req["must_refuse_topics"]), "",
    ]
    if req.get("ungrounded_requests"):
        lines += ["## Flagged by the groundability guard",
                  "The documents do not support these requests, so the agent will be told to refuse them:", ""]
        for u in req["ungrounded_requests"]:
            lines.append(f"- **{u['topic']}** ({u['status']}): {u['reason']}")
        lines.append("")
    if req.get("partially_supported"):
        lines += ["## Only partly supported by the documents", ""]
        for u in req["partially_supported"]:
            lines.append(f"- **{u['topic']}**: {u['reason']}")
        lines.append("")
    if req.get("tool_needs"):
        lines += ["## Tools the brief asks for", ""]
        for t in req["tool_needs"]:
            lines.append(f"- {t['tool']}: \"{clip(t['evidence'], 120)}\"")
        lines.append("")
    lines += ["## Assumptions", bl(req["assumptions"]), "", "## Clarifying Q&A"]
    for x in req["clarifying_qa"]:
        lines.append(f"- **Q:** {x['question']}\n  **A:** {x['answer']} _({x['basis']})_")
    return "\n".join(lines) + "\n"
