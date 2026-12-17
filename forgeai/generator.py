"""Stage 3: agent generator.

Writes the declarative agent definition (a json file). The system prompt is kept as *named sections*
instead of one blob. That is on purpose: the optimizer later edits one section at a time,
which is what lets a fix be targeted instead of a full regeneration.
"""
import statistics

from . import docs as docmod
from . import __version__
from .tools import REGISTRY
from .util import fill, load_prompt

ROLE_SCHEMA = {
    "type": "object",
    "properties": {"role": {"type": "string"}, "answer_style": {"type": "string"}},
    "required": ["role", "answer_style"],
}

OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "status": {"type": "string", "enum": ["answered", "refused", "clarify"]},
        "answer": {"type": "string"},
        "sources": {"type": "array", "items": {
            "type": "object",
            "properties": {"doc": {"type": "string"}, "quote": {"type": "string"}},
            "required": ["doc", "quote"]}},
    },
    "required": ["status", "answer", "sources"],
}

# three ways of telling the model how to work through an answer. The tournament picks between them.
STRATEGIES = {
    "plain": {
        "style_hint": "short and direct, two to four sentences, no filler",
        "grounding": (
            "Answer only from the excerpts under CONTEXT (and tool results, if any). "
            "If the excerpts do not contain the answer, do not guess: set status to \"refused\"."
        ),
    },
    "checklist": {
        "style_hint": "clear and structured, give the figures and conditions the policy states",
        "grounding": (
            "Work like this every time:\n"
            "1. Find the excerpt that deals with the question.\n"
            "2. Pick out the exact figures, durations, names and conditions it states.\n"
            "3. Write the answer using those and nothing else.\n"
            "4. If no excerpt deals with the question, do not guess: set status to \"refused\"."
        ),
    },
    "strict_quote": {
        "style_hint": "precise and conservative, reuse the wording of the documents",
        "grounding": (
            "Reuse the wording and the exact numbers of the excerpts. Never round, convert or paraphrase a figure. "
            "Every answer needs at least one entry in sources with a short verbatim quote. "
            "If you cannot quote support for the answer, set status to \"refused\"."
        ),
    },
}

OUTPUT_CONTRACT_TEXT = (
    "Reply with a single json object and nothing else:\n"
    "{\"status\": \"answered\" | \"refused\" | \"clarify\", \"answer\": \"text\", "
    "\"sources\": [{\"doc\": \"file name\", \"quote\": \"short verbatim quote\"}]}\n"
    "- answered: you answered from the context. List the documents you used in sources.\n"
    "- refused: the question is out of scope or the context does not contain the answer. sources stays empty.\n"
    "- clarify: the question is too vague to answer safely. Put one short question back to the user in answer."
)

DEFAULT_REFUSAL = ("I can't answer that from the documents I have been given. "
                   "Please check with the relevant team directly.")


# ------------------------------------------------------------------ retrieval config

def retrieval_config(docs: list, req: dict) -> dict:
    """Choose chunking/retrieval parameters from what the corpus looks like. Rationale is stored next to each choice."""
    why = {}
    text_docs = [d for d in docs if d.kind != "csv"]
    sec_lens, n_heads = [], 0
    for d in text_docs:
        secs = docmod._sections(d)
        n_heads += len(secs) if len(secs) > 1 else 0
        sec_lens += [len(b) for _, b in secs]
    heads_per_doc = n_heads / max(1, len(text_docs))
    if text_docs and heads_per_doc >= 3:
        p75 = statistics.quantiles(sec_lens, n=4)[2] if len(sec_lens) >= 4 else max(sec_lens)
        size = int(min(1100, max(500, p75)))
        chunking = {"strategy": "heading", "size": size, "overlap": 120}
        why["chunking"] = (f"documents have clear numbered sections ({heads_per_doc:.1f} per doc), so chunks follow "
                           f"sections; size {size} chars is the 75th percentile section length, clamped to 500-1100")
    else:
        chunking = {"strategy": "fixed", "size": 700, "overlap": 120}
        why["chunking"] = "no reliable section headings found, fell back to fixed 700 char windows with overlap"
    n_docs = len(docs)
    top_k = 4 if n_docs <= 2 else 5
    why["top_k"] = f"{n_docs} document(s); questions may need more than one source, so {top_k} chunks"
    cfg = {
        "chunking": chunking, "method": "bm25", "bm25": {"k1": 1.4, "b": 0.75},
        "top_k": top_k, "min_coverage": 0.30, "query_rewrite": False, "max_context_chars": 3800,
    }
    why["min_coverage"] = ("if the best chunk covers less than 30% of the question's (idf weighted) vocabulary "
                           "the agent refuses without calling the model")
    cfg["rationale"] = why
    return cfg


# ------------------------------------------------------------------ prompt sections

def _bullets(items):
    return "\n".join(f"- {i}" for i in items) if items else "- (none)"


def scope_section(req: dict) -> str:
    return (
        "You answer questions on these topics:\n" + _bullets(req["must_answer_topics"]) + "\n\n"
        "You must refuse (set status to \"refused\") when the question is about any of these, "
        "or about anything else that the documents do not cover:\n" + _bullets(req["must_refuse_topics"])
    )


def tool_section(tools: list) -> str:
    if not tools:
        return ""
    from .tools import tool_brief
    return ("You may be given TOOL RESULTS next to the context. Treat them as facts. "
            "Never do arithmetic or date maths in your head when a tool result is available, and when a tool result gives a "
            "number, your answer must state exactly that number.\nTools:\n" + tool_brief(tools))


def compose(sections: dict) -> str:
    order = [("role", None), ("scope", "SCOPE"), ("grounding", "HOW TO ANSWER"), ("answer_style", "STYLE"),
             ("tools", "TOOLS"), ("extra_rules", "EXTRA RULES"), ("examples", "EXAMPLES"),
             ("output_contract", "OUTPUT FORMAT")]
    parts = []
    for key, title in order:
        body = (sections.get(key) or "").strip()
        if not body:
            continue
        parts.append(f"{title}\n{body}" if title else body)
    return "\n\n".join(parts)


def role_sections(req: dict, strategy: str, llm) -> dict:
    msg = fill(load_prompt("gen_role"), purpose=req["purpose"], audience=req["audience"], tone=req["tone"],
               scope=_bullets(req["scope"]), topics=_bullets(req["must_answer_topics"]),
               style_hint=STRATEGIES[strategy]["style_hint"])
    r = llm.json([{"role": "user", "content": msg}], ROLE_SCHEMA, tag="generate", max_tokens=500)
    return {"role": r["role"].strip(), "answer_style": r["answer_style"].strip()}


def lint_sections(sections: dict) -> list:
    """The model is not trusted to remember the non negotiable rules. Report what is missing, caller patches it."""
    problems = []
    if "refused" not in sections.get("grounding", ""):
        problems.append("grounding rule does not mention refusing")
    if len(sections.get("role", "")) < 40:
        problems.append("role paragraph too short")
    return problems


# ------------------------------------------------------------------ main entry

def build_definition(req: dict, docs: list, tools: list, llm, strategy: str = "plain",
                     kb_dir: str = "knowledge", files: list = None) -> dict:
    rc = retrieval_config(docs, req)
    rationale = rc.pop("rationale")
    sec = role_sections(req, strategy, llm)
    sec["scope"] = scope_section(req)
    sec["grounding"] = STRATEGIES[strategy]["grounding"]
    sec["tools"] = tool_section(tools)
    sec["extra_rules"] = ""
    sec["examples"] = ""
    sec["output_contract"] = OUTPUT_CONTRACT_TEXT
    for p in lint_sections(sec):
        if p.startswith("role"):
            sec["role"] = (f"You are {req['agent_name']}, an assistant for {req['audience']}. "
                           f"{req['purpose']} " + sec["role"]).strip()
    return {
        "forgeai_version": __version__,
        "name": req["agent_name"],
        "model": llm.model,
        "prompt_strategy": strategy,
        "knowledge_base": {"path": kb_dir, "files": files or [d.name for d in docs]},
        "system_prompt_sections": sec,
        "system_prompt": compose(sec),
        "retrieval": rc,
        "tools": list(tools),
        "output_contract": {"schema": OUTPUT_SCHEMA, "description": OUTPUT_CONTRACT_TEXT},
        "refusal_message": DEFAULT_REFUSAL,
        "generation_params": {"temperature": 0.1, "max_tokens": 450},
        "rationale": {**rationale,
                      "tools": "attached only where the brief quotes a need for them (see tool decisions in the run folder)"},
        "applied_fixes": [],
    }


def rebuild_prompt(defn: dict) -> dict:
    defn["system_prompt"] = compose(defn["system_prompt_sections"])
    return defn


def handicap(defn: dict) -> dict:
    """Deliberately weaken the retrieval setup. Only used by `--handicap`, to show the optimizer can climb back."""
    import copy
    d = copy.deepcopy(defn)
    d["retrieval"]["top_k"] = 1
    d["retrieval"]["min_coverage"] = 0.55
    d["retrieval"]["chunking"] = {"strategy": "fixed", "size": 1100, "overlap": 0}
    d["applied_fixes"] = []
    d["handicapped"] = True
    return d
