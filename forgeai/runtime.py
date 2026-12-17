"""The agent runtime. One class, loads any definition produced by the factory.

Used by the chat runner and by the evaluator, so what gets tested is exactly what gets shipped.
"""
import re
from dataclasses import dataclass, field
from pathlib import Path

from . import docs as docmod
from .retrieval import BM25Index
from .tools import REGISTRY, run_tool, tool_brief
from .util import fill, load_prompt, norm, read_json

PLAN_SCHEMA = {
    "type": "object",
    "properties": {"tool": {"type": "string"}, "args": {"type": "object"}},
    "required": ["tool", "args"],
}
REWRITE_SCHEMA = {"type": "object", "properties": {"keywords": {"type": "string"}}, "required": ["keywords"]}


@dataclass
class AgentResult:
    status: str
    answer: str
    sources: list = field(default_factory=list)
    trace: dict = field(default_factory=dict)


class Agent:
    def __init__(self, definition: dict, kb_root, llm):
        self.d = definition
        self.llm = llm
        self.kb_root = Path(kb_root)
        all_docs = docmod.load_folder(self.kb_root)
        wanted = set(definition["knowledge_base"].get("files") or [])
        self.docs = [d for d in all_docs if not wanted or d.name in wanted] or all_docs
        self.rebuild_index()
        self.csv_rows = [r for d in self.docs if d.kind == "csv" for r in d.rows]

    @classmethod
    def from_file(cls, def_path, llm, kb_root=None):
        def_path = Path(def_path)
        d = read_json(def_path)
        root = Path(kb_root) if kb_root else def_path.parent / d["knowledge_base"]["path"]
        return cls(d, root, llm)

    def rebuild_index(self):
        r = self.d["retrieval"]
        self.chunks = docmod.chunk_docs(self.docs, r["chunking"])
        self.index = BM25Index(self.chunks, **r["bm25"])

    # ------------------------------------------------------------ pipeline
    def ask(self, question: str, history: list = None) -> AgentResult:
        r = self.d["retrieval"]
        trace = {"question": question}

        extra = ""
        if r.get("query_rewrite"):
            try:
                kw = self.llm.json([{"role": "user", "content": fill(load_prompt("agent_rewrite_query"), question=question)}],
                                   REWRITE_SCHEMA, tag="agent", max_tokens=80)
                extra = kw.get("keywords", "")
            except Exception:
                extra = ""
            trace["expanded_with"] = extra
        hits = self.index.search(question, top_k=r["top_k"], extra_terms=extra)
        trace["retrieved"] = [{"chunk": h.chunk.id, "score": round(h.score, 2), "coverage": round(h.coverage, 2)} for h in hits]
        trace["retrieved_text"] = [h.chunk.display for h in hits]

        context = self._context(hits)
        tool_results = self._run_tools(question, context, trace) if self.d["tools"] else []

        best_cov = hits[0].coverage if hits else 0.0
        trace["best_coverage"] = round(best_cov, 3)
        if not tool_results and best_cov < r["min_coverage"]:
            trace["short_circuit"] = "coverage below min_coverage, refused without calling the model"
            return AgentResult("refused", self.d["refusal_message"], [], trace)

        user = self._user_message(question, context, tool_results)
        msgs = [{"role": "system", "content": self.d["system_prompt"]}]
        for q, a in (history or [])[-2:]:
            msgs += [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
        msgs.append({"role": "user", "content": user})
        gp = self.d["generation_params"]
        schema = self.d["output_contract"]["schema"]
        try:
            out = self.llm.json(msgs, schema, temperature=gp["temperature"], max_tokens=gp["max_tokens"], tag="agent")
            trace["contract_ok"] = True
        except Exception as e:
            trace["contract_ok"] = False
            trace["error"] = str(e)[:200]
            return AgentResult("error", "", [], trace)

        status = out.get("status", "answered")
        answer = str(out.get("answer", "")).strip()
        srcs = self._check_sources(out.get("sources", []), hits, trace)
        if status == "answered" and not answer:
            trace["contract_ok"] = False
        if status == "refused" and not answer:
            answer = self.d["refusal_message"]   # the model sometimes refuses with an empty string
        trace["context_text"] = context + ("\n" + str(tool_results) if tool_results else "")
        return AgentResult(status, answer, srcs, trace)

    # ------------------------------------------------------------ helpers
    def _context(self, hits) -> str:
        budget = self.d["retrieval"].get("max_context_chars", 3800)
        parts, used = [], 0
        for i, h in enumerate(hits, 1):
            block = f"({i}) {h.chunk.display}"
            if used + len(block) > budget and parts:
                break
            parts.append(block)
            used += len(block)
        return "\n\n".join(parts) if parts else "(no relevant excerpts found)"

    def _user_message(self, question, context, tool_results) -> str:
        msg = f"CONTEXT (excerpts from the documents):\n{context}\n\n"
        if tool_results:
            msg += "TOOL RESULTS:\n" + "\n".join(f"- {t['tool']}({t['args']}) -> {t['result']}" for t in tool_results) + "\n\n"
        return msg + f"QUESTION: {question}"

    def _run_tools(self, question, context, trace) -> list:
        results, calls = [], []
        for _ in range(2):
            already = ""
            if results:
                already = "Tool results so far:\n" + "\n".join(f"- {r['tool']} -> {r['result']}" for r in results) + "\n\n"
            msg = fill(load_prompt("agent_plan_tool"), tools=tool_brief(self.d["tools"]), already=already,
                       question=question, context=context[:1800])
            try:
                plan = self.llm.json([{"role": "user", "content": msg}], PLAN_SCHEMA, tag="agent", max_tokens=150)
            except Exception:
                break
            name = plan.get("tool", "none")
            if name not in self.d["tools"]:
                break  # "none", or the model invented a tool we never attached
            args = plan.get("args") or {}
            if any(r["tool"] == name and r["args"] == args for r in results):
                break  # same call again, the model is looping
            res = run_tool(name, args, self.csv_rows)
            results.append({"tool": name, "args": args, "result": res})
            calls.append({"tool": name, "args": args, "result": res})
        trace["tool_calls"] = calls
        return results

    def _check_sources(self, sources, hits, trace) -> list:
        corpus = norm(" ".join(h.chunk.text for h in hits))
        names = {h.chunk.doc for h in hits}
        good, bad = [], 0
        for s in sources if isinstance(sources, list) else []:
            if not isinstance(s, dict):
                bad += 1
                continue
            q = norm(str(s.get("quote", "")))
            doc = str(s.get("doc", ""))
            if q and q in corpus and doc in names:
                good.append({"doc": doc, "quote": s["quote"]})
            else:
                bad += 1
        trace["citations_valid"] = len(good)
        trace["citations_invalid"] = bad
        return good
